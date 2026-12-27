<p align="center">
  <img src="assets/banner.jpg" alt="GPT Inspired Transformer Banner" width="100%" />
</p>

<h1 align="center">GPT Inspired Transformer</h1>

<p align="center">
  <strong>A 10.82M-parameter Decoder-Only Transformer built from scratch in PyTorch</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.6.0" />
  <img src="https://img.shields.io/badge/Parameters-10.82M-0EA5E9?style=for-the-badge" alt="10.82M Parameters" />
  <img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge" alt="MIT License" />
  <a href="https://colab.research.google.com/github/Yug-dev0/GPT-Inspired-Transformer/blob/main/notebooks/Detailed_Explanation.ipynb">
    <img src="https://img.shields.io/badge/Open%20In-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open In Colab" />
  </a>
</p>

---

## Overview

**GPT Inspired Transformer** is a clean, modular PyTorch implementation of an autoregressive **decoder-only Transformer** built from scratch. Inspired by *"Attention Is All You Need"* (Vaswani et al., 2017) and OpenAI's *"Language Models are Unsupervised Multitask Learners"* (GPT-2), the model learns character-level linguistic patterns, dialogue structure, and narrative style from the _Classroom of the Elite_ light novel corpus.

### Key Highlights

- **Built from Scratch:** Custom implementations of causal self-attention (`Head`), parallel multi-head attention (`MultiHeadAttention`), feed-forward layers (`FeedForward` supporting `ReLU` & `GELU`), Pre-LN Transformer blocks (`Block`), and autoregressive sampling (`GPTLanguageModel.generate`).
- **Pre-LN Architecture & Hardware Support:** Applies `LayerNorm` before each attention and feed-forward sub-block—plus a final `LayerNorm` before the language modeling head—and auto-selects **CUDA**, **Apple Silicon MPS**, or CPU via `get_default_device()`.
- **Dual Tokenizers & Decoding Strategies:** Supports both the 106-char `CharTokenizer` (compatible with the 10.82M checkpoint) and trainable UTF-8 byte-level **`BPETokenizer`**, plus `temperature`, `top-k`, `top-p` (nucleus), repetition penalty, greedy decoding, and token streaming.
- **Pre-trained Weights Included:** Comes ready to run out of the box with [`model_weights/transformer_model_weights.pth`](model_weights/transformer_model_weights.pth) (`strict=True` verified) alongside portable `gpt-bundle-v1` checkpoints saving config, tokenizer, and metrics.
- **Unified CLI, Diagnostics & Automated Tests:** Includes [`gpt_model.cli`](src/gpt_model/cli.py), throughput benchmarking, causal-mask invariance & attention-entropy checks, and a comprehensive [`tests/`](tests/) `pytest` suite.

---

## Model Architecture

Unlike the original encoder-decoder Transformer (which uses cross-attention between encoder and decoder), GPT uses a **decoder-only** stack with **causal (lower-triangular) masking** so each token can only attend to itself and previous tokens.

<p align="center">
  <img src="assets/gpt_architecture.jpg" alt="GPT Inspired Transformer Pre-LN Decoder Architecture" width="48%" />
  &nbsp;&nbsp;
  <img src="assets/attention.png" alt="Original Vaswani et al. Transformer Reference Diagram" width="46%" />
</p>

<p align="center">
  <em>Left: Implemented Pre-LN Decoder-Only GPT architecture &nbsp;|&nbsp; Right: Original Transformer reference ("Attention Is All You Need")</em>
</p>

### Hyperparameters (`src/gpt_model/config.py`)

| Component | Setting | Description |
| :--- | :--- | :--- |
| **Total Parameters** | `10.82M` (`10,820,458`) | Trainable weights across embeddings, 6 blocks, and LM head |
| **Context Window (`block_size`)** | `256` | Maximum token context length per sequence |
| **Batch Size (`batch_size`)** | `64` | Independent sequences processed in parallel |
| **Embedding Dim (`n_embd`)** | `384` | Token & positional embedding width |
| **Attention Heads (`n_head`)** | `6` | Parallel attention heads (`head_size = 384 / 6 = 64`) |
| **Decoder Layers (`n_layer`)** | `6` | Stacked Pre-LN Transformer blocks |
| **FFN Hidden Size** | `1536` (`4 * n_embd`) | Linear expansion with configurable `ReLU` or `GELU` activation |
| **Dropout (`dropout`)** | `0.2` | Applied on attention weights, multi-head projection, and FFN |
| **Optimizer & Schedule** | `AdamW` (`weight_decay=0.01`), `3e-4` | Grouped decay (2D weights only), warmup + cosine LR decay, grad clip (`1.0`) |
| **Accelerators** | Auto (`CUDA` / `MPS` / `CPU`) | Supports NVIDIA GPUs, Apple Silicon MPS, and CPU fallback |

---

## Dataset

The model is trained on [`data/Classroom of the Elite novels 1st year.txt`](data/Classroom%20of%20the%20Elite%20novels%201st%20year.txt) using character-level tokenization (`TextDataset`):

- **Total Characters:** `5,359,238`
- **Total Lines:** `180,474`
- **Vocabulary Size:** `106` unique characters (`stoi` / `itos` mappings)
- **Train / Validation Split:** `90%` training / `10%` validation

---

## Training & Performance

Training was logged on an NVIDIA **A100 GPU** (see [`src/gpt_model/logs.txt`](src/gpt_model/logs.txt)), reducing negative log-likelihood (cross-entropy) loss from **`4.7432`** at initialization down to **`0.8638` (train)** and **`0.9729` (validation)** at step 15,500.

<p align="center">
  <img src="assets/loss_plot.png" alt="Training and Validation Loss Progression" width="90%" />
</p>

| Training Step | Train Loss | Validation Loss |
| :---: | :---: | :---: |
| `0` | `4.7432` | `4.7415` |
| `1,000` | `1.2379` | `1.2496` |
| `5,000` | `0.9338` | `1.0196` |
| `10,000` | `0.8660` | `0.9762` |
| `15,500` | `0.8638` | `0.9729` |

Chunked validation evaluation on the 10.82M weights (`gpt_model.cli eval --split val`) also measures **2.613 perplexity**, **1.3857 bits per character (BPC)**, and **70.7% next-character accuracy**, while [`scripts/plot_training.py`](scripts/plot_training.py) regenerates loss curves headlessly from `src/gpt_model/logs.txt`.

### Model Diagnostics & Telemetry

- **Causal Mask Verification:** `verify_causal_invariance()` confirms `0.0` maximum logit drift when future tokens change.
- **Attention Inspection:** `attention_entropy()` and `top_attended_positions()` report per-block Shannon entropy and head focus via `Head.last_attn`.
- **Weight & Convergence Health:** `weight_health_report()` checks for NaN/Inf and RMS weight magnitude; `loss_summary()` summarizes NLL reduction across runs.

---

## Sample Generated Text

Running `test.py` with the pre-trained checkpoint generates character-by-character novel-style prose and dialogue:

> _“What’s up with Tachibana-senpai’s posite tourn for the mess, then?”_
>
> _“Don’t get problement. That would’ve also just changed once, right? It was contempting either. I wondered if they came in the handrest.”_
>
> _EVents closerously and hold to go in terror. Outcome #1 wouldn’t be wasting the worse unforms about the school alter for an experienced day._

---

## Project Structure

```text
GPT-Inspired-Transformer/
├── .github/workflows/ci.yml             # Lint, pytest, and CLI verification CI
├── assets/
│   ├── banner.jpg                       # Project hero banner
│   ├── gpt_architecture.jpg             # Pre-LN Decoder-Only GPT diagram
│   ├── attention.png                    # Vaswani et al. Transformer diagram
│   └── loss_plot.png                    # Training & validation loss curve
├── data/
│   └── Classroom of the Elite novels 1st year.txt
├── model_weights/
│   └── transformer_model_weights.pth    # Pre-trained 10.82M-param checkpoint
├── notebooks/
│   └── Detailed_Explanation.ipynb       # Step-by-step Colab notebook
├── scripts/
│   ├── plot_training.py                 # Headless training curve plotter from logs.txt
│   └── verify_repo.py                   # Checkpoint, causal mask & repo integrity checker
├── src/
│   └── gpt_model/
│       ├── model/
│       │   ├── attention.py             # Causal Head (with last_attn) & MultiHeadAttention
│       │   ├── feed_forward.py          # Position-wise MLP (ReLU / GELU)
│       │   ├── transformer_block.py     # Pre-LN Decoder Block + Residuals
│       │   └── gpt.py                   # GPTLanguageModel, from_pretrained, & generate()
│       ├── config.py                    # ModelConfig, MPS/CUDA/CPU auto-device, JSON I/O
│       ├── data_loader.py               # Corpus & tokenizer-backed batch loader
│       ├── tokenizer.py                 # CharTokenizer, BPETokenizer, compression_report
│       ├── sampling.py                  # Temperature, top-k, top-p, repetition penalty, greedy
│       ├── checkpoint.py                # Raw .pth & gpt-bundle-v1 checkpoint serialization
│       ├── metrics.py                   # Perplexity, BPC, accuracy, split eval & throughput
│       ├── diagnostics.py               # Param audit, causal check, entropy & weight health
│       ├── trainer.py                   # Grouped AdamW, warmup+cosine LR, early stopping
│       ├── cli.py                       # Unified CLI (info, generate, eval, train, tokenize, diagnostics)
│       ├── benchmark.py                 # Throughput benchmark across model presets
│       ├── main.py                      # Standalone training CLI script
│       ├── test.py                      # Standalone pre-trained sampling CLI script
│       ├── evaluate.py                  # Standalone checkpoint evaluation script
│       ├── logs.txt                     # Recorded training metrics
│       └── requirements.txt             # Clean UTF-8 dependencies
├── tests/                               # Comprehensive pytest unit & integration suite
├── CONTRIBUTING.md
├── LICENSE
├── Makefile                             # test, info, generate, evaluate, train, benchmark targets
├── pyproject.toml                       # Package & pytest/ruff configuration
├── requirements.txt                     # Root dependencies
└── README.md
```

---

## Getting Started

### 1. Create a virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"        # Or: pip install -r requirements.txt
```

### 2. Unified CLI Workflows (`gpt_model.cli`)

```bash
# Inspect corpus, 10.82M parameter layout, causal invariance, and checkpoint metadata
PYTHONPATH=src python3 -m gpt_model.cli info

# Generate with custom prompts, top-k, top-p (nucleus), repetition penalty, or --greedy
PYTHONPATH=src python3 -m gpt_model.cli generate \
  --weights model_weights/transformer_model_weights.pth \
  --prompt "Ayanokoji " --max-new-tokens 300 --top-k 40 --top-p 0.9 --temperature 0.85

# Evaluate validation NLL, perplexity, bits per character, and accuracy
PYTHONPATH=src python3 -m gpt_model.cli eval \
  --weights model_weights/transformer_model_weights.pth --split val --max-chunks 32

# Train a custom model (with either Char or trainable BPE tokenizer) & save bundle checkpoint
PYTHONPATH=src python3 -m gpt_model.cli train --tokenizer bpe --bpe-vocab-size 320 --save checkpoints/bpe.pt

# Inspect causal invariance, attention entropy, and weight health on a prompt
PYTHONPATH=src python3 -m gpt_model.cli diagnostics --weights model_weights/transformer_model_weights.pth
```

### 3. Standalone Scripts, Benchmarks & Automated Tests

```bash
python3 src/gpt_model/test.py --prompt "Suzune " --top-k 40 --temperature 0.8
python3 src/gpt_model/evaluate.py --eval-iters 50
PYTHONPATH=src python3 -m gpt_model.benchmark --presets tiny small --steps 10
python3 scripts/plot_training.py --out /tmp/loss.png
python3 scripts/verify_repo.py
make test                      # runs full pytest suite (tests/)
```

---

## Implemented Enhancements & Roadmap

- [x] **Byte-Pair Encoding (`BPETokenizer`):** UTF-8 byte-level BPE training, encoding, serialization, and compression stats in [`tokenizer.py`](src/gpt_model/tokenizer.py).
- [x] **Advanced Decoding Strategies:** `top-k`, `top-p` (nucleus), `temperature`, `repetition_penalty`, greedy decoding, and token streaming in [`sampling.py`](src/gpt_model/sampling.py) & `GPTLanguageModel.generate`.
- [x] **Apple Silicon MPS Support:** Automatic `CUDA -> MPS -> CPU` accelerator resolution via `get_default_device()` in [`config.py`](src/gpt_model/config.py).
- [x] **Bundle Checkpointing & Custom-Prompt CLI:** Full config + tokenizer + weights serialization ([`checkpoint.py`](src/gpt_model/checkpoint.py)) and rich CLI workflows ([`cli.py`](src/gpt_model/cli.py)).
- [x] **Diagnostics, Throughput Benchmark & Test Suite:** Grouped AdamW decay, warmup + cosine LR schedule, attention diagnostics, `scripts/verify_repo.py`, CI workflow, and automated `pytest` verification.
- [ ] **KV-Cache Decoding & FlashAttention-2 Backend:** Optional cached key/value incremental decoding for fast long-context generation.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

## Author

- **Name:** Yug Patel
- **Email:** [yug.dev04@gmail.com](mailto:yug.dev04@gmail.com)
- **GitHub:** [https://github.com/Yug-dev0](https://github.com/Yug-dev0)
