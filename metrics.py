"""Accuracy + inversion-effect metric (paper §3.1)."""
import math

import torch


@torch.no_grad()
def count_correct(logits: torch.Tensor, targets: torch.Tensor) -> int:
    return int((logits.argmax(dim=1) == targets).sum().item())


def accuracy_lost(acc_up: float, acc_inv: float) -> float:
    """Percent of upright accuracy lost to inversion: (Acc_up - Acc_inv) / Acc_up.

    Returns NaN when there is no upright accuracy to lose.
    """
    if acc_up <= 0:
        return math.nan
    return (acc_up - acc_inv) / acc_up
