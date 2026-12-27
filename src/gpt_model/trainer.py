import math
import time

import torch


def configure_optimizer(model, learning_rate, weight_decay=0.01):
    """Build AdamW separating weight-decayed 2D matrices from 1D biases and LayerNorm weights."""
    decay_params = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=learning_rate)


def compute_lr(step, config):
    """Compute step learning rate with optional linear warmup and cosine decay."""
    lr = config.learning_rate
    if getattr(config, "lr_schedule", "cosine") != "cosine" or config.max_iters <= 1:
        return lr
    warmup = min(getattr(config, "warmup_iters", 0), max(0, config.max_iters // 5))
    min_lr = getattr(config, "min_lr", lr * 0.1)
    if warmup > 0 and step < warmup:
        return lr * (step + 1) / warmup
    denom = max(1, config.max_iters - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / denom))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


class Trainer:
    """AdamW trainer with LR schedule, gradient clipping, early stopping, and history logging."""

    def __init__(self, model, dataset, config, patience=None, save_best_path=None):
        self.model = model
        self.dataset = dataset
        self.config = config
        self.patience = patience
        self.save_best_path = save_best_path
        self.optimizer = configure_optimizer(model, config.learning_rate, getattr(config, "weight_decay", 0.01))
        self.history = {"steps": [], "train_loss": [], "val_loss": [], "lr": []}

    @torch.no_grad()
    def estimate_loss(self):
        out = {}
        was_training = self.model.training
        self.model.eval()
        try:
            for split in ["train", "val"]:
                losses = torch.zeros(self.config.eval_iters)
                for k in range(self.config.eval_iters):
                    X, Y = self.dataset.get_batch(split)
                    _, loss = self.model(X, Y)
                    losses[k] = loss.item()
                out[split] = float(losses.mean().item())
        finally:
            self.model.train(was_training)
        return out

    def train(self, verbose=True):
        best_val = float("inf")
        best_state = None
        stale_evals = 0
        g = torch.Generator().manual_seed(getattr(self.config, "seed", 1337))
        t0 = time.perf_counter()

        for step in range(self.config.max_iters):
            lr = compute_lr(step, self.config)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            if step % self.config.eval_interval == 0 or step == self.config.max_iters - 1:
                losses = self.estimate_loss()
                self.history["steps"].append(step)
                self.history["train_loss"].append(losses["train"])
                self.history["val_loss"].append(losses["val"])
                self.history["lr"].append(lr)
                if verbose:
                    print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                    stale_evals = 0
                    if self.save_best_path:
                        torch.save(best_state, self.save_best_path)
                else:
                    stale_evals += 1
                    if self.patience is not None and stale_evals >= self.patience:
                        break

            xb, yb = self.dataset.get_batch("train", generator=g)
            _, loss = self.model(xb, yb)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_clip = getattr(self.config, "grad_clip", 0.0)
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.optimizer.step()

        if best_state is not None:
            self.model.load_state_dict(best_state)
        elapsed = max(1e-6, time.perf_counter() - t0)
        tokens_seen = self.config.max_iters * self.config.batch_size * self.config.block_size
        return {
            "best_val_loss": best_val,
            "final_train_loss": self.history["train_loss"][-1] if self.history["train_loss"] else None,
            "final_val_loss": self.history["val_loss"][-1] if self.history["val_loss"] else None,
            "elapsed_sec": round(elapsed, 3),
            "tokens_per_sec": round(tokens_seen / elapsed, 1),
        }
