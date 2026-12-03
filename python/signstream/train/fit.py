"""Training loop: class-weighted cross-entropy, Adam, early stopping on val loss."""

from dataclasses import dataclass

import torch
from torch import nn

from signstream.data.labels import LABELS
from signstream.train.dataset import batches
from signstream.train.model import mlp


@dataclass(frozen=True)
class Config:
    hidden: tuple[int, ...] = (256, 128)
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 100  # max epochs
    patience: int = 5  # stop after this many epochs without a lower val loss
    seed: int = 0


def class_weights(y: torch.Tensor) -> torch.Tensor:
    """Inverse class frequency, so every label weighs the same in the loss."""
    return len(y) / (len(LABELS) * torch.bincount(y, minlength=len(LABELS)).float())


def fit(X: torch.Tensor, y: torch.Tensor, cfg: Config,
        val: tuple[torch.Tensor, torch.Tensor]) -> tuple[nn.Module, list[float]]:
    """Train an MLP on CPU; same data and cfg -> same model.

    Stops after cfg.patience epochs without a lower val loss and keeps the best
    epoch's weights. Returns (model in eval mode, val loss per epoch).
    """
    torch.manual_seed(cfg.seed)  # weights init and dropout
    model = mlp(cfg.hidden, cfg.dropout)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(cfg.seed)
    losses, best, best_epoch, state = [], float("inf"), 0, None
    for _ in range(cfg.epochs):
        model.train()
        for xb, yb in batches(X, y, cfg.batch_size, shuffle=True, generator=gen):
            if len(xb) < 2:  # BatchNorm needs 2+ samples
                continue
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            losses.append(loss_fn(model(val[0]), val[1]).item())
        if losses[-1] < best:
            best, best_epoch = losses[-1], len(losses)
            state = {k: v.clone() for k, v in model.state_dict().items()}
        elif len(losses) - best_epoch >= cfg.patience:
            break
    model.load_state_dict(state)
    return model.eval(), losses
