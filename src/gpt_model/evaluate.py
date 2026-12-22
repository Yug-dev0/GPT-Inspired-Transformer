import argparse
import math

import torch

try:
    from .config import ModelConfig
    from .data_loader import TextDataset
    from .model.gpt import GPTLanguageModel
except ImportError:
    from config import ModelConfig
    from data_loader import TextDataset
    from model.gpt import GPTLanguageModel


def get_batch(data, block_size, batch_size, device, generator=None):
    """Sample a contiguous batch of `(input, target)` token sequences."""
    if len(data) <= block_size:
        raise ValueError(f"Dataset split length {len(data)} must exceed block_size {block_size}")
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate_model(model, train_data, val_data, config, seed=1337):
    """Compute train/validation NLL loss and perplexity."""
    was_training = model.training
    model.eval()
    device = config.device
    g = torch.Generator().manual_seed(seed)
    results = {}
    try:
        for name, split in (("train", train_data), ("val", val_data)):
            losses = []
            for _ in range(config.eval_iters):
                x, y = get_batch(split, config.block_size, config.batch_size, device, generator=g)
                _, loss = model(x, y)
                losses.append(float(loss.item()))
            mean_loss = float(sum(losses) / len(losses))
            results[f"{name}_loss"] = mean_loss
            results[f"{name}_perplexity"] = float(math.exp(min(mean_loss, 50.0)))
    finally:
        model.train(was_training)
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate GPTLanguageModel weights on train/val splits.")
    parser.add_argument("--data", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--eval-iters", type=int, default=200)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config = ModelConfig(eval_iters=args.eval_iters, device=args.device or "")
    dataset = TextDataset(config).load_data(args.data or config.data_path)

    model = GPTLanguageModel(config, dataset.vocab_size)
    weights_path = args.weights or config.weights_path
    state_dict = torch.load(weights_path, map_location=config.device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(config.device)

    evaluation_results = evaluate_model(model, dataset.train_data, dataset.val_data, config)
    print("Model Evaluation Results:")
    for metric, value in evaluation_results.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
