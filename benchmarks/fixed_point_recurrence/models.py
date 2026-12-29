"""Seven-tuple Prelude-Core-Coda Looped & Unrolled Transformer architectures.

Implements the survey's unified formalism M = (P_phi, F_theta, Phi, psi, K, h, C_omega)
(Definition 2.1, Section 2.1; Algorithm 1, Section 2.2) across five matched variants:
  1. unrolled_iso_param  : L_core=1, R=1 (matched N_unique to looped models)
  2. unrolled_iso_flop   : L_core=4 distinct blocks, R=1 (matched L_eff & FLOPs at R=4)
  3. looped_pure_carry   : Shared core, Phi_in(H, X) = H, H^(r) = F_theta(H^(r-1))
  4. looped_input_inject : Shared core, additive input recall Phi_add(H, X) = H + X (Eq. 7)
  5. looped_rlt_damped   : Input recall + rectified damped update (Eq. 35):
                           H^(r) = (1 - eta) H^(r-1) + eta * RMSNorm(F_theta(H^(r-1) + X))

Also provides exact parameter/FLOP accounting (Propositions 2.1-2.2 & Appendix B.1)
and dynamical fixed-point + Jacobian spectral-norm power-iteration telemetry (Sec. 3.5).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_VARIANTS: tuple[str, ...] = (
    "unrolled_iso_param",
    "unrolled_iso_flop",
    "looped_pure_carry",
    "looped_input_inject",
    "looped_rlt_damped",
)


@dataclass(frozen=True)
class ModelConfig:
    variant: str
    vocab_size: int
    num_classes: int
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 256
    r_train: int = 4
    damping_init: float = 0.5
    rope_base: float = 10000.0


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization without learnable shift."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class CausalTransformerBlock(nn.Module):
    """Pre-RMSNorm causal self-attention (with RoPE) + SwiGLU-style / GELU FFN block."""

    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, rope_base: float = 10000.0
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self._rope_cache: dict[tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope_cos_sin(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (seq_len, device, dtype)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        half = self.head_dim // 2
        inv_freq = 1.0 / (
            self.rope_base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
        )
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        cos = angles.cos().to(dtype)[None, None, :, :]
        sin = angles.sin().to(dtype)[None, None, :, :]
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        cos, sin = self._get_rope_cos_sin(seq_len, x.device, x.dtype)
        half = self.head_dim // 2
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        q = torch.cat([qt[..., :half] * cos - qt[..., half:] * sin, qt[..., :half] * sin + qt[..., half:] * cos], dim=-1)
        k = torch.cat([kt[..., :half] * cos - kt[..., half:] * sin, kt[..., :half] * sin + kt[..., half:] * cos], dim=-1)

        out = F.scaled_dot_product_attention(q, k, vt, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class RecurrentDepthTransformer(nn.Module):
    """Unified Prelude-Core-Coda model covering all five benchmark variants."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown variant {cfg.variant!r}")
        self.cfg = cfg
        self.is_looped = cfg.variant.startswith("looped_")

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = CausalTransformerBlock(
            cfg.d_model, cfg.n_heads, cfg.d_ff, rope_base=cfg.rope_base
        )

        if cfg.variant == "unrolled_iso_flop":
            self.core_layers = nn.ModuleList(
                [
                    CausalTransformerBlock(
                        cfg.d_model, cfg.n_heads, cfg.d_ff, rope_base=cfg.rope_base
                    )
                    for _ in range(cfg.r_train)
                ]
            )
        else:
            self.core_layers = nn.ModuleList(
                [
                    CausalTransformerBlock(
                        cfg.d_model, cfg.n_heads, cfg.d_ff, rope_base=cfg.rope_base
                    )
                ]
            )

        if cfg.variant == "looped_rlt_damped":
            # Learnable scalar damping gate eta = sigmoid(damping_logit) in (0, 1)
            init_logit = math.log(cfg.damping_init / (1.0 - cfg.damping_init))
            self.damping_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
            self.state_norm = RMSNorm(cfg.d_model)
        else:
            self.damping_logit = None
            self.state_norm = None

        self.coda = CausalTransformerBlock(
            cfg.d_model, cfg.n_heads, cfg.d_ff, rope_base=cfg.rope_base
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.num_classes, bias=False)

    def core_step(self, h_prev: torch.Tensor, x_pre: torch.Tensor) -> torch.Tensor:
        """Execute a single recurrent core transition H^(r) = T(H^(r-1), X_pre)."""
        core = self.core_layers[0]
        if self.cfg.variant == "looped_pure_carry":
            return core(h_prev)
        if self.cfg.variant == "looped_input_inject":
            return core(h_prev + x_pre)
        if self.cfg.variant == "looped_rlt_damped":
            assert self.damping_logit is not None and self.state_norm is not None
            eta = torch.sigmoid(self.damping_logit)
            proposal = self.state_norm(core(h_prev + x_pre))
            return (1.0 - eta) * h_prev + eta * proposal
        raise RuntimeError(f"core_step called on non-looped variant {self.cfg.variant}")

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        """Apply shared Coda C_omega and linear classification head."""
        return self.head(self.final_norm(self.coda(h)))

    def forward(
        self,
        tokens: torch.Tensor,
        num_loops: int | None = None,
        return_trajectory: bool = False,
    ) -> dict[str, object]:
        """Run Prelude -> Core (R iterations or unrolled stack) -> Coda.

        Returns dict with:
          - 'logits': final readout logits (B, S, num_classes)
          - 'step_logits': list of logits per loop r=1..R (if return_trajectory)
          - 'states': list [H^(0), H^(1), ..., H^(R)] (if return_trajectory)
          - 'x_pre': prelude output X_pre (if return_trajectory)
        """
        x0 = self.embed(tokens)
        x_pre = self.prelude(x0)

        if not self.is_looped:
            h = x_pre
            states = [h]
            for layer in self.core_layers:
                h = layer(h)
                states.append(h)
            logits = self.readout(h)
            out: dict[str, object] = {"logits": logits}
            if return_trajectory:
                out["states"] = states
                out["x_pre"] = x_pre
                out["step_logits"] = [logits]
            return out

        r_steps = self.cfg.r_train if num_loops is None else num_loops
        h = x_pre
        states = [h]
        step_logits: list[torch.Tensor] = []
        for _ in range(r_steps):
            h = self.core_step(h, x_pre)
            states.append(h)
            if return_trajectory:
                step_logits.append(self.readout(h))

        logits = step_logits[-1] if return_trajectory else self.readout(h)
        out = {"logits": logits}
        if return_trajectory:
            out["states"] = states
            out["x_pre"] = x_pre
            out["step_logits"] = step_logits
        return out

    def count_parameters(self) -> dict[str, int]:
        """Exact unique and effective parameter counts (Proposition 2.1)."""
        n_unique = sum(p.numel() for p in self.parameters())
        n_core_block = sum(p.numel() for p in self.core_layers[0].parameters())
        l_pre, l_coda = 1, 1
        if self.is_looped:
            l_core_unique = 1
            l_eff_train = l_pre + self.cfg.r_train * l_core_unique + l_coda
            n_eff_train = n_unique + (self.cfg.r_train - 1) * n_core_block
        else:
            l_core_unique = len(self.core_layers)
            l_eff_train = l_pre + l_core_unique + l_coda
            n_eff_train = n_unique
        return {
            "n_unique": int(n_unique),
            "n_core_block": int(n_core_block),
            "n_eff_at_r_train": int(n_eff_train),
            "l_pre": l_pre,
            "l_core_unique": l_core_unique,
            "l_coda": l_coda,
            "l_eff_at_r_train": l_eff_train,
        }

    def estimate_forward_flops(self, seq_len: int, num_loops: int | None = None) -> int:
        """Analytic forward FLOPs per sequence (Proposition 2.2 / Appendix B.1).

        Each CausalTransformerBlock performs:
          - QKV + Out projections: 2 * S * 4 * d^2 = 8 S d^2
          - Attention QK^T + AV : 4 * S^2 * d
          - FFN (fc1 + fc2)     : 2 * S * (2 * d * d_ff) = 4 S d d_ff
        Plus final classification head: 2 * S * d * C.
        """
        d = self.cfg.d_model
        d_ff = self.cfg.d_ff
        block_flops = seq_len * (8 * d * d + 4 * d * d_ff) + 4 * seq_len * seq_len * d
        if self.is_looped:
            r = self.cfg.r_train if num_loops is None else num_loops
            n_blocks = 1 + r + 1
        else:
            n_blocks = 1 + len(self.core_layers) + 1
        head_flops = 2 * seq_len * d * self.cfg.num_classes
        return int(n_blocks * block_flops + head_flops)


def estimate_jacobian_spectral_norm(
    step_fn,
    h_point: torch.Tensor,
    n_power_iters: int = 8,
    eps: float = 1e-3,
    seed: int = 0,
) -> float:
    """Estimate ||J_step(H)||_2 via directional-JVP / exact-VJP power iteration (Def. 3.1 / Sec. 3.5).

    Alternates u <- J v / ||J v|| (second-order central directional derivative in
    no_grad mode, O(eps^2) error) and v <- J^T u / ||J^T u|| (exact reverse-mode VJP
    with retain_graph=False). Keeps peak memory O(1) with zero double-backward overhead.
    """
    h = h_point.detach()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(h.shape, generator=gen, dtype=h.dtype).to(h.device)
    v = v / (v.norm() + 1e-12)

    sigma = 0.0
    for _ in range(n_power_iters):
        with torch.no_grad():
            y_pos = step_fn(h + eps * v)
            y_neg = step_fn(h - eps * v)
            u = (y_pos - y_neg) / (2.0 * eps)
        u_norm = float(u.norm().item())
        if u_norm < 1e-12:
            return 0.0
        u = u / u_norm

        h_req = h.detach().requires_grad_(True)
        with torch.enable_grad():
            y = step_fn(h_req)
            v_next = torch.autograd.grad(
                y, h_req, grad_outputs=u, retain_graph=False, create_graph=False
            )[0].detach()
        sigma = float(v_next.norm().item())
        if sigma < 1e-12:
            return 0.0
        v = v_next / sigma

    return sigma


@torch.no_grad()
def compute_trajectory_telemetry(
    model: RecurrentDepthTransformer,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    eval_depths: tuple[int, ...] = (1, 2, 4, 8, 16),
    jacobian_batch_cap: int = 16,
    jacobian_iters: int = 8,
) -> dict[str, object]:
    """Evaluate accuracy, fixed-point residuals, norm drift, and Jacobian spectral norm.

    Implements the Readout Blind Spot & Dynamical Stability probes of Survey Sec. 3.5
    and Section 10.4 (Items 5-7).
    """
    model.eval()
    max_r = max(eval_depths) if model.is_looped else 1
    out = model(tokens, num_loops=max_r, return_trajectory=True)
    states: list[torch.Tensor] = out["states"]  # type: ignore[assignment]
    step_logits: list[torch.Tensor] = out["step_logits"]  # type: ignore[assignment]
    x_pre: torch.Tensor = out["x_pre"]  # type: ignore[assignment]

    if not model.is_looped:
        logits = out["logits"]
        preds = logits.argmax(dim=-1)  # type: ignore[union-attr]
        tok_acc = float((preds == targets).float().mean().item())
        final_acc = float((preds[:, -1] == targets[:, -1]).float().mean().item())
        h_last = states[-1]
        rms_norm = float(h_last.pow(2).mean().sqrt().item())
        return {
            "by_depth": {
                "1": {
                    "token_acc": tok_acc,
                    "final_pos_acc": final_acc,
                    "rms_hidden_norm": rms_norm,
                }
            },
            "overthinking_drop_token": 0.0,
            "overthinking_drop_final": 0.0,
            "best_depth_final": 1,
            "best_final_pos_acc": final_acc,
        }

    by_depth: dict[str, dict[str, float]] = {}
    for r in eval_depths:
        logits_r = step_logits[r - 1]
        preds_r = logits_r.argmax(dim=-1)
        tok_acc = float((preds_r == targets).float().mean().item())
        final_acc = float((preds_r[:, -1] == targets[:, -1]).float().mean().item())

        h_r = states[r]
        h_prev = states[r - 1]
        diff = h_r - h_prev
        abs_res = float(diff.norm(dim=-1).mean().item())
        rel_res = float(
            (diff.norm(dim=-1) / (h_r.norm(dim=-1) + 1e-8)).mean().item()
        )
        rms_norm = float(h_r.pow(2).mean().sqrt().item())
        cos_sim = float(F.cosine_similarity(h_r, h_prev, dim=-1).mean().item())

        # Local Jacobian spectral norm proxy ||J_T(H^(r-1))||_2 on a fixed slice
        b_cap = min(jacobian_batch_cap, h_prev.shape[0])
        x_slice = x_pre[:b_cap].detach()
        h_slice = h_prev[:b_cap].detach()
        spec_norm = estimate_jacobian_spectral_norm(
            lambda h_in: model.core_step(h_in, x_slice),
            h_slice,
            n_power_iters=jacobian_iters,
            seed=100 + r,
        )

        by_depth[str(r)] = {
            "token_acc": tok_acc,
            "final_pos_acc": final_acc,
            "abs_residual": abs_res,
            "rel_residual": rel_res,
            "rms_hidden_norm": rms_norm,
            "step_cosine_sim": cos_sim,
            "jacobian_spectral_norm": spec_norm,
        }

    tok_accs = [by_depth[str(r)]["token_acc"] for r in eval_depths]
    final_accs = [by_depth[str(r)]["final_pos_acc"] for r in eval_depths]
    best_idx = max(range(len(eval_depths)), key=lambda i: final_accs[i])
    eta_val = (
        float(torch.sigmoid(model.damping_logit).item())
        if model.damping_logit is not None
        else None
    )

    result: dict[str, object] = {
        "by_depth": by_depth,
        "overthinking_drop_token": float(max(tok_accs) - tok_accs[-1]),
        "overthinking_drop_final": float(max(final_accs) - final_accs[-1]),
        "best_depth_final": int(eval_depths[best_idx]),
        "best_final_pos_acc": float(final_accs[best_idx]),
    }
    if eta_val is not None:
        result["learned_damping_eta"] = eta_val
    return result
