"""Deterministic Group I algorithmic state-tracking tasks for depth & length extrapolation.

Tasks directly probe the expressivity and recurrence-depth boundaries surveyed in
Sections 3.1-3.2 (Theorem 3.1; Merrill & Sabharwal, 2025):
  1. parity_z2 : Cumulative binary parity (Z_2 prefix XOR)
  2. modsum_z5 : Cumulative modular prefix sum (Z_5 running sum)
  3. group_s3  : Non-abelian symmetric group S_3 prefix composition (|S_3| = 6)
"""

from __future__ import annotations

from dataclasses import dataclass
import torch


# Explicit enumeration of the symmetric group S_3 (permutations of (0, 1, 2)):
# 0: e=(0,1,2), 1: (0,2,1), 2: (1,0,2), 3: (1,2,0), 4: (2,0,1), 5: (2,1,0)
S3_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)
_PERM_TO_IDX = {p: i for i, p in enumerate(S3_PERMS)}


def _build_s3_cayley_table() -> list[list[int]]:
    """Build 6x6 Cayley multiplication table where (a * b)(k) = b[a[k]]."""
    table: list[list[int]] = []
    for a in S3_PERMS:
        row: list[int] = []
        for b in S3_PERMS:
            composed = (b[a[0]], b[a[1]], b[a[2]])
            row.append(_PERM_TO_IDX[composed])
        table.append(row)
    return table


S3_CAYLEY_TABLE: tuple[tuple[int, ...], ...] = tuple(
    tuple(r) for r in _build_s3_cayley_table()
)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    vocab_size: int
    num_classes: int
    description: str


TASK_SPECS: dict[str, TaskSpec] = {
    "parity_z2": TaskSpec(
        name="parity_z2",
        vocab_size=2,
        num_classes=2,
        description="Cumulative binary parity (Z_2 prefix XOR)",
    ),
    "modsum_z5": TaskSpec(
        name="modsum_z5",
        vocab_size=5,
        num_classes=5,
        description="Cumulative modular prefix sum modulo 5 (Z_5)",
    ),
    "group_s3": TaskSpec(
        name="group_s3",
        vocab_size=6,
        num_classes=6,
        description="Non-abelian symmetric group S_3 prefix word composition",
    ),
}


def compute_targets(task: str, tokens: torch.Tensor) -> torch.Tensor:
    """Compute exact prefix targets y_t for every position t in [0, S-1].

    Args:
        task: One of TASK_SPECS keys.
        tokens: LongTensor of shape (B, S).

    Returns:
        LongTensor of shape (B, S) containing ground-truth prefix states.
    """
    if task == "parity_z2":
        return torch.cumsum(tokens, dim=-1) % 2
    if task == "modsum_z5":
        return torch.cumsum(tokens, dim=-1) % 5
    if task == "group_s3":
        cayley = torch.tensor(S3_CAYLEY_TABLE, dtype=torch.long, device=tokens.device)
        bsz, seq_len = tokens.shape
        out = torch.empty((bsz, seq_len), dtype=torch.long, device=tokens.device)
        state = tokens[:, 0]
        out[:, 0] = state
        for t in range(1, seq_len):
            state = cayley[state, tokens[:, t]]
            out[:, t] = state
        return out
    raise ValueError(f"Unknown task: {task!r}. Expected one of {sorted(TASK_SPECS)}.")


def sample_batch(
    task: str,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically sample a (tokens, targets) batch on CPU then move to device."""
    spec = TASK_SPECS[task]
    tokens = torch.randint(
        low=0,
        high=spec.vocab_size,
        size=(batch_size, seq_len),
        generator=generator,
        dtype=torch.long,
    )
    targets = compute_targets(task, tokens)
    return tokens.to(device), targets.to(device)
