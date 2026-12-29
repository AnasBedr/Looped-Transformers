"""Unit tests for the Fixed-Point Recurrence Benchmark and catalog validation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from benchmarks.fixed_point_recurrence.models import (
    MODEL_VARIANTS,
    ModelConfig,
    RecurrentDepthTransformer,
    compute_trajectory_telemetry,
    estimate_jacobian_spectral_norm,
)
from benchmarks.fixed_point_recurrence.tasks import (
    S3_CAYLEY_TABLE,
    S3_PERMS,
    TASK_SPECS,
    compute_targets,
    sample_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_s3_group_axioms():
    """Verify S_3 Cayley table satisfies identity, closure, and associativity."""
    assert len(S3_PERMS) == 6
    assert len(S3_CAYLEY_TABLE) == 6
    # Identity element 0
    for a in range(6):
        assert S3_CAYLEY_TABLE[0][a] == a
        assert S3_CAYLEY_TABLE[a][0] == a
    # Associativity and non-commutativity
    non_comm = 0
    for a in range(6):
        for b in range(6):
            if S3_CAYLEY_TABLE[a][b] != S3_CAYLEY_TABLE[b][a]:
                non_comm += 1
            for c in range(6):
                lhs = S3_CAYLEY_TABLE[S3_CAYLEY_TABLE[a][b]][c]
                rhs = S3_CAYLEY_TABLE[a][S3_CAYLEY_TABLE[b][c]]
                assert lhs == rhs
    assert non_comm > 0


@pytest.mark.parametrize("task", list(TASK_SPECS.keys()))
def test_task_targets_exact(task: str):
    """Check prefix target computation on explicit sequences."""
    gen = torch.Generator().manual_seed(7)
    tokens, targets = sample_batch(task, batch_size=8, seq_len=12, generator=gen)
    assert tokens.shape == (8, 12)
    assert targets.shape == (8, 12)
    # Position 0 target equals input token for all three group tasks
    assert torch.equal(targets[:, 0], tokens[:, 0])
    if task == "parity_z2":
        x = torch.tensor([[1, 0, 1, 1, 0]], dtype=torch.long)
        assert compute_targets(task, x).tolist() == [[1, 1, 0, 1, 1]]
    elif task == "modsum_z5":
        x = torch.tensor([[3, 4, 2, 1]], dtype=torch.long)
        assert compute_targets(task, x).tolist() == [[3, 2, 4, 0]]


def test_parameter_and_flop_accounting_controls():
    """Verify Iso-Parameter and Iso-FLOP control invariants (Props. 2.1-2.2)."""
    common = dict(vocab_size=5, num_classes=5, d_model=32, n_heads=4, d_ff=64, r_train=4)
    m_param = RecurrentDepthTransformer(ModelConfig(variant="unrolled_iso_param", **common))
    m_flop = RecurrentDepthTransformer(ModelConfig(variant="unrolled_iso_flop", **common))
    m_carry = RecurrentDepthTransformer(ModelConfig(variant="looped_pure_carry", **common))
    m_inj = RecurrentDepthTransformer(ModelConfig(variant="looped_input_inject", **common))
    m_rlt = RecurrentDepthTransformer(ModelConfig(variant="looped_rlt_damped", **common))

    p_param = m_param.count_parameters()
    p_flop = m_flop.count_parameters()
    p_carry = m_carry.count_parameters()
    p_inj = m_inj.count_parameters()
    p_rlt = m_rlt.count_parameters()

    # Exact Iso-Parameter match between unrolled_iso_param and looped_pure_carry / looped_input_inject
    assert p_param["n_unique"] == p_carry["n_unique"] == p_inj["n_unique"]
    # looped_rlt_damped adds only 1 damping scalar + 1 RMSNorm weight vector (d_model + 1 params)
    assert p_rlt["n_unique"] == p_carry["n_unique"] + common["d_model"] + 1
    # Effective parameter count at R_train=4 equals unrolled_iso_flop unique count
    assert p_carry["n_eff_at_r_train"] == p_flop["n_unique"]
    assert p_carry["l_eff_at_r_train"] == p_flop["l_eff_at_r_train"] == 6

    # Exact Iso-FLOP match at R_train=4 across all sequence lengths
    for seq_len in (16, 32):
        assert m_flop.estimate_forward_flops(seq_len) == m_carry.estimate_forward_flops(seq_len, num_loops=4)
        assert m_carry.estimate_forward_flops(seq_len, num_loops=8) > m_flop.estimate_forward_flops(seq_len)


def test_jacobian_spectral_norm_on_known_linear_map():
    """Verify JVP/VJP power iteration recovers the exact dominant singular value of a matrix."""
    gen = torch.Generator().manual_seed(42)
    a = torch.randn(12, 12, generator=gen)
    true_sigma = float(torch.linalg.svdvals(a)[0].item())
    h0 = torch.randn(2, 4, 12, generator=gen)
    est = estimate_jacobian_spectral_norm(
        lambda h: h @ a.T,
        h0,
        n_power_iters=25,
        seed=0,
    )
    assert abs(est - true_sigma) / true_sigma < 1e-3


@pytest.mark.parametrize("variant", MODEL_VARIANTS)
def test_all_variants_forward_backward_and_telemetry(variant: str):
    """Smoke-test forward, backward, OOD length, and trajectory telemetry for every variant."""
    torch.manual_seed(0)
    cfg = ModelConfig(
        variant=variant,
        vocab_size=6,
        num_classes=6,
        d_model=32,
        n_heads=4,
        d_ff=64,
        r_train=4,
    )
    model = RecurrentDepthTransformer(cfg)
    gen = torch.Generator().manual_seed(11)
    tokens, targets = sample_batch("group_s3", batch_size=4, seq_len=16, generator=gen)

    out = model(tokens, num_loops=4, return_trajectory=True)
    logits = out["logits"]
    assert logits.shape == (4, 16, 6)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 6), targets.reshape(-1))
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0

    # OOD length S=24 with depth extrapolation R in {1, 2, 4, 8}
    ood_tokens, ood_targets = sample_batch("group_s3", batch_size=4, seq_len=24, generator=gen)
    tel = compute_trajectory_telemetry(
        model,
        ood_tokens,
        ood_targets,
        eval_depths=(1, 2, 4, 8),
        jacobian_batch_cap=2,
        jacobian_iters=4,
    )
    if variant.startswith("looped_"):
        assert set(tel["by_depth"].keys()) == {"1", "2", "4", "8"}
        for r_key in ("1", "2", "4", "8"):
            m = tel["by_depth"][r_key]
            assert m["rel_residual"] >= 0.0
            assert m["jacobian_spectral_norm"] >= 0.0
    else:
        assert set(tel["by_depth"].keys()) == {"1"}


def test_catalog_portal_script_check():
    """Verify scripts/build_portal.py --check passes cleanly on repo catalog."""
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_portal.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"build_portal.py --check failed: {res.stderr}\n{res.stdout}"
    data = json.loads((REPO_ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
    kohli = next(p for p in data["papers"] if p["bibkey"] == "kohli2026loop")
    assert kohli["modality"] == "Language"
    assert kohli["venue"] == "COLM (2604.07822)"
