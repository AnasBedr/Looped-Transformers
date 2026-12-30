#!/usr/bin/env python3
"""Run the unified Looped vs. Unrolled Fixed-Point & Depth-Recurrence Benchmark.

Trains matched models across Group I algorithmic state-tracking tasks (Z_2 parity,
Z_5 modular prefix sum, S_3 non-abelian group composition) on S_train=16 and
evaluates in-distribution (S=16) and out-of-distribution length extrapolation
(S=32, S=48) across test-time loop depths R in {1, 2, 4, 8, 16}, recording
accuracy, overthinking drop, fixed-point residuals, norm drift, and Jacobian
spectral norm proxies per Section 10.4 of *A Survey of Looped Transformers*.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time
import torch
import torch.nn.functional as F

from benchmarks.fixed_point_recurrence.models import (
    MODEL_VARIANTS,
    ModelConfig,
    RecurrentDepthTransformer,
    compute_trajectory_telemetry,
)
from benchmarks.fixed_point_recurrence.tasks import TASK_SPECS, sample_batch


def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_and_evaluate(
    task: str,
    variant: str,
    seed: int,
    *,
    d_model: int,
    n_heads: int,
    d_ff: int,
    r_train: int,
    train_len: int,
    eval_lens: tuple[int, ...],
    eval_depths: tuple[int, ...],
    train_steps: int,
    batch_size: int,
    eval_samples: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> dict[str, object]:
    set_deterministic(seed)
    spec = TASK_SPECS[task]
    cfg = ModelConfig(
        variant=variant,
        vocab_size=spec.vocab_size,
        num_classes=spec.num_classes,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        r_train=r_train,
    )
    model = RecurrentDepthTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_steps, eta_min=lr * 0.1
    )

    train_gen = torch.Generator(device="cpu").manual_seed(seed * 1000 + 17)
    t0 = time.perf_counter()
    model.train()

    # Linearly increasing progressive step weights across r=1..R_train for looped models
    # (identical objective across pure_carry, input_inject, and rlt_damped).
    step_weights = [float(r) for r in range(1, r_train + 1)]
    weight_sum = sum(step_weights)
    step_weights = [w / weight_sum for w in step_weights]

    final_train_loss = 0.0
    for step in range(1, train_steps + 1):
        tokens, targets = sample_batch(
            task, batch_size=batch_size, seq_len=train_len, generator=train_gen, device=device
        )
        optimizer.zero_grad(set_to_none=True)
        if model.is_looped:
            out = model(tokens, num_loops=r_train, return_trajectory=True)
            step_logits = out["step_logits"]
            loss = sum(
                w * F.cross_entropy(logits_r.reshape(-1, spec.num_classes), targets.reshape(-1))
                for w, logits_r in zip(step_weights, step_logits)
            )
        else:
            out = model(tokens, return_trajectory=False)
            logits = out["logits"]
            loss = F.cross_entropy(logits.reshape(-1, spec.num_classes), targets.reshape(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        final_train_loss = float(loss.item())

    train_wall_s = time.perf_counter() - t0

    # Deterministic held-out evaluation sets shared across variants for each (task, seed, S)
    eval_metrics: dict[str, object] = {}
    for seq_len in eval_lens:
        eval_gen = torch.Generator(device="cpu").manual_seed(99000 + seq_len * 31 + seed)
        ev_tokens, ev_targets = sample_batch(
            task, batch_size=eval_samples, seq_len=seq_len, generator=eval_gen, device=device
        )
        eval_metrics[f"S={seq_len}"] = compute_trajectory_telemetry(
            model,
            ev_tokens,
            ev_targets,
            eval_depths=eval_depths,
        )

    param_info = model.count_parameters()
    flop_info = {
        f"S={s}_R={r}": model.estimate_forward_flops(seq_len=s, num_loops=r)
        for s in eval_lens
        for r in (eval_depths if model.is_looped else (1,))
    }

    return {
        "task": task,
        "variant": variant,
        "seed": seed,
        "config": asdict(cfg),
        "params": param_info,
        "forward_flops_per_seq": flop_info,
        "train_steps": train_steps,
        "train_wall_seconds": round(train_wall_s, 3),
        "final_train_loss": round(final_train_loss, 6),
        "eval": eval_metrics,
    }


def aggregate_runs(runs: list[dict[str, object]], eval_lens: tuple[int, ...], eval_depths: tuple[int, ...]) -> dict[str, object]:
    """Compute mean +/- std summaries grouped by (task, variant)."""
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for run in runs:
        key = (str(run["task"]), str(run["variant"]))
        grouped.setdefault(key, []).append(run)

    summary: dict[str, dict[str, object]] = {}
    for (task, variant), group in sorted(grouped.items()):
        task_dict = summary.setdefault(task, {})
        is_looped = variant.startswith("looped_")
        depths = eval_depths if is_looped else (1,)
        eval_summary: dict[str, object] = {}

        for seq_len in eval_lens:
            s_key = f"S={seq_len}"
            depth_agg: dict[str, dict[str, dict[str, float]]] = {}
            for r in depths:
                r_key = str(r)
                metric_keys = list(group[0]["eval"][s_key]["by_depth"][r_key].keys())  # type: ignore[index]
                depth_agg[r_key] = {}
                for mk in metric_keys:
                    vals = [
                        float(g["eval"][s_key]["by_depth"][r_key][mk])  # type: ignore[index]
                        for g in group
                    ]
                    mean_v = statistics.mean(vals)
                    std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
                    depth_agg[r_key][mk] = {
                        "mean": round(mean_v, 6),
                        "std": round(std_v, 6),
                    }

            ot_final = [float(g["eval"][s_key]["overthinking_drop_final"]) for g in group]  # type: ignore[index]
            ot_token = [float(g["eval"][s_key]["overthinking_drop_token"]) for g in group]  # type: ignore[index]
            best_final = [float(g["eval"][s_key]["best_final_pos_acc"]) for g in group]  # type: ignore[index]
            eval_summary[s_key] = {
                "by_depth": depth_agg,
                "overthinking_drop_final": {
                    "mean": round(statistics.mean(ot_final), 6),
                    "std": round(statistics.stdev(ot_final) if len(ot_final) > 1 else 0.0, 6),
                },
                "overthinking_drop_token": {
                    "mean": round(statistics.mean(ot_token), 6),
                    "std": round(statistics.stdev(ot_token) if len(ot_token) > 1 else 0.0, 6),
                },
                "best_final_pos_acc": {
                    "mean": round(statistics.mean(best_final), 6),
                    "std": round(statistics.stdev(best_final) if len(best_final) > 1 else 0.0, 6),
                },
            }

        task_dict[variant] = {
            "n_seeds": len(group),
            "params": group[0]["params"],
            "train_wall_seconds_mean": round(
                statistics.mean(float(g["train_wall_seconds"]) for g in group), 3
            ),
            "eval": eval_summary,
        }

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=list(TASK_SPECS.keys()), choices=list(TASK_SPECS.keys()))
    parser.add_argument("--variants", nargs="+", default=list(MODEL_VARIANTS), choices=list(MODEL_VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--r-train", type=int, default=4)
    parser.add_argument("--train-len", type=int, default=16)
    parser.add_argument("--eval-lens", nargs="+", type=int, default=[16, 32, 48])
    parser.add_argument("--eval-depths", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--train-steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--device", default="auto", help="Device ('auto', 'cuda', or 'cpu')")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "benchmark_results.json",
    )
    args = parser.parse_args(argv)

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(resolved_device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Running Fixed-Point Recurrence Benchmark on {device} ({gpu_name})", flush=True)

    eval_lens = tuple(args.eval_lens)
    eval_depths = tuple(args.eval_depths)

    runs: list[dict[str, object]] = []
    t_all = time.perf_counter()
    for task in args.tasks:
        for variant in args.variants:
            for seed in args.seeds:
                res = train_and_evaluate(
                    task=task,
                    variant=variant,
                    seed=seed,
                    d_model=args.d_model,
                    n_heads=args.n_heads,
                    d_ff=args.d_ff,
                    r_train=args.r_train,
                    train_len=args.train_len,
                    eval_lens=eval_lens,
                    eval_depths=eval_depths,
                    train_steps=args.train_steps,
                    batch_size=args.batch_size,
                    eval_samples=args.eval_samples,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    device=device,
                )
                runs.append(res)
                s16 = res["eval"][f"S={eval_lens[0]}"]  # type: ignore[index]
                s32 = res["eval"][f"S={eval_lens[1]}"] if len(eval_lens) > 1 else s16  # type: ignore[index]
                r_key = str(args.r_train if variant.startswith("looped_") else 1)
                r_max = str(max(eval_depths) if variant.startswith("looped_") else 1)
                id_acc = s16["by_depth"][r_key]["final_pos_acc"]  # type: ignore[index]
                ood_r4 = s32["by_depth"][r_key]["final_pos_acc"]  # type: ignore[index]
                ood_rmax = s32["by_depth"][r_max]["final_pos_acc"]  # type: ignore[index]
                ot = s16["overthinking_drop_final"]  # type: ignore[index]
                print(
                    f"[{task:9s} | {variant:19s} | seed={seed}] "
                    f"loss={res['final_train_loss']:.4f} | "
                    f"S=16@{r_key}: {id_acc:.3f} | S=32@{r_key}: {ood_r4:.3f} | "
                    f"S=32@{r_max}: {ood_rmax:.3f} | OT16={ot:+.3f} | {res['train_wall_seconds']:.1f}s",
                    flush=True,
                )

    total_wall = time.perf_counter() - t_all
    summary = aggregate_runs(runs, eval_lens=eval_lens, eval_depths=eval_depths)

    payload = {
        "benchmark": "Looped vs. Unrolled Transformer Fixed-Point Convergence & Depth-Recurrence Micro-Benchmark",
        "survey_reference": "A Survey of Looped Transformers (Su, 2026; HAL hal-05922742)",
        "reporting_protocol": {
            "group": "Group I (Algorithmic & Formal-Expressivity Studies, Section 10.4)",
            "items_covered": [1, 2, 3, 4, 5, 6, 7, 11],
            "item_1_unique_and_effective_params": "Reported per variant in summary[task][variant]['params']",
            "item_2_effective_depth_and_schedule": f"L_pre=1, L_core=1 (or 4 unrolled), L_coda=1; R_train={args.r_train}, R_test={list(eval_depths)}",
            "item_3_state_interface_phi": "Compared across pure_carry (Phi=id), input_inject (Phi_add Eq. 7), and rlt_damped (Phi_add + rectified convex damping Eq. 35)",
            "item_4_fair_comparison_controls": "unrolled_iso_param (Iso-Parameter) and unrolled_iso_flop (Iso-FLOP at R_train=4)",
            "item_5_depth_performance_curves": f"Evaluated at R in {list(eval_depths)} across S in {list(eval_lens)}",
            "item_6_overthinking_drop": "Reported as max_r Acc(r) - Acc(R_max) for both token and final-position accuracy",
            "item_7_dynamical_telemetry": "abs_residual, rel_residual, rms_hidden_norm, step_cosine_sim, and local Jacobian spectral norm proxy ||J_T(H)||_2",
            "item_11_reproducibility": f"PyTorch {torch.__version__}, deterministic seeds {args.seeds}, device={gpu_name}",
        },
        "environment": {
            "torch_version": torch.__version__,
            "device_type": device.type,
            "device_name": gpu_name,
            "total_wall_seconds": round(total_wall, 2),
        },
        "hyperparameters": {
            "tasks": args.tasks,
            "variants": args.variants,
            "seeds": args.seeds,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "d_ff": args.d_ff,
            "r_train": args.r_train,
            "train_len": args.train_len,
            "eval_lens": list(eval_lens),
            "eval_depths": list(eval_depths),
            "train_steps": args.train_steps,
            "batch_size": args.batch_size,
            "eval_samples": args.eval_samples,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
        },
        "summary": summary,
        "runs": runs,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete benchmark results to {args.output} ({total_wall:.1f}s total).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
