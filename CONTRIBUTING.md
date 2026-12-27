# Contributing

Contributions, architectural experiments, and bug fixes are welcome.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Validation & Checkpoint Compatibility

Before opening a pull request, run:

```bash
make test
python3 scripts/verify_repo.py
```

### Preserving Pre-trained Weights Compatibility

[`model_weights/transformer_model_weights.pth`](model_weights/transformer_model_weights.pth) stores the 10.82M-parameter (`210`-tensor) state dictionary for `GPTLanguageModel`. Any refactor to `src/gpt_model/model/` must preserve existing module and buffer names (`token_embedding_table`, `position_embedding_table`, `blocks`, `sa.heads.*.tril`, `ln_f`, `lm_head`) so `test_pretrained_weights.py` continues to load with `strict=True`.

## Maintainer

- **Name:** Yug Patel
- **GitHub:** [@Yug-dev0](https://github.com/Yug-dev0)
- **Email:** [yug.dev04@gmail.com](mailto:yug.dev04@gmail.com)
