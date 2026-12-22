import argparse

import torch

try:
    from .config import ModelConfig
    from .data_loader import TextDataset
    from .model.gpt import GPTLanguageModel
except ImportError:
    from config import ModelConfig
    from data_loader import TextDataset
    from model.gpt import GPTLanguageModel


def main():
    parser = argparse.ArgumentParser(description="Generate text from pre-trained GPTLanguageModel weights.")
    parser.add_argument("--data", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config = ModelConfig(device=args.device or "", seed=args.seed)
    dataset = TextDataset(config).load_data(args.data or config.data_path)

    model = GPTLanguageModel(config, dataset.vocab_size)
    weights_path = args.weights or config.weights_path
    state_dict = torch.load(weights_path, map_location=config.device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(config.device)

    if args.prompt:
        context = torch.tensor([dataset.encode(args.prompt)], dtype=torch.long, device=config.device)
    else:
        context = torch.zeros((1, 1), dtype=torch.long, device=config.device)

    g = torch.Generator(device=config.device).manual_seed(args.seed)
    generated = model.generate(
        context,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        generator=g,
    )
    print(dataset.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
