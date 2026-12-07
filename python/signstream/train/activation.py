"""Single-time activation offline: the Python copy of src/pipeline/activation.cpp,
to tune tau on recorded takes, and the Levenshtein distance to score it.
"""

import numpy as np

from signstream.data.labels import LABELS

IDLE = LABELS.index("idle")


def activate(probs: np.ndarray, tau: float, window: int = 10, rearm: int = 15) -> list[tuple[int, int]]:
    """(frame, label) fired over probs (T, len(LABELS)), as Activation::step frame by frame.

    Mean of the last `window` frames; the top sign fires when it beats the second
    by more than tau, idle left out. Another sign fires at once; the same sign
    again only after `rearm` idle frames in a row.
    """
    signs = probs[:, :IDLE].astype(np.float32)
    tau = np.float32(tau)
    fired, last, idle = [], -1, 0
    for f in range(len(probs)):
        idle = idle + 1 if probs[f].argmax() == IDLE else 0
        if idle >= rearm:
            last = -1
        n = min(f + 1, window)
        sums = signs[f + 1 - n:f + 1].sum(0)
        top, second = np.argsort(-sums, kind="stable")[:2]
        if sums[top] - sums[second] > tau * n and top != last:
            last = int(top)
            fired.append((f, last))
    return fired


def levenshtein(a: list, b: list) -> int:
    """Edit distance: insertions, deletions and substitutions turning a into b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diag, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (x != y))
    return row[-1]
