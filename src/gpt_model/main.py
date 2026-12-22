import argparse

import torch

try:
    from .config import ModelConfig
    from .data_loader import TextDataset
    from .model.gpt import GPTLanguageModel
    from .trainer import Trainer
except ImportError:
    from config import ModelConfig
    from data_loader import TextDataset
    from model.gpt import GPTLanguageModel
    from trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train GPTLanguageModel on the character corpus.")
    parser.add_argument("--data", default=None)
    parser.add_argument("--max-iters", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--save", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config = ModelConfig(
        max_iters=args.max_iters,
        batch_size=args.batch_size,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        device=args.device or "",
    )
    torch.manual_seed(config.seed)

    dataset = TextDataset(config).load_data(args.data or config.data_path)
    model = GPTLanguageModel(config, dataset.vocab_size).to(config.device)
    print(f"{model.num_parameters() / 1e6:.2f}M parameters")

    trainer = Trainer(model, dataset, config, save_best_path=args.save)
    trainer.train()

    context = torch.zeros((1, 1), dtype=torch.long, device=config.device)
    output_ids = model.generate(
        context,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(dataset.decode(output_ids[0].tolist()))


if __name__ == "__main__":
    main()
