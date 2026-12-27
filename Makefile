PYTHON ?= python3

.PHONY: test verify info generate evaluate train benchmark clean

test:
	$(PYTHON) -m pytest -v

verify:
	$(PYTHON) scripts/verify_repo.py --quick

info:
	PYTHONPATH=src $(PYTHON) -m gpt_model.cli info

generate:
	PYTHONPATH=src $(PYTHON) -m gpt_model.cli generate --weights model_weights/transformer_model_weights.pth --max-new-tokens 400 --top-k 40 --temperature 0.9

evaluate:
	PYTHONPATH=src $(PYTHON) -m gpt_model.cli eval --weights model_weights/transformer_model_weights.pth --eval-iters 20

train:
	PYTHONPATH=src $(PYTHON) -m gpt_model.cli train --max-iters 500

benchmark:
	PYTHONPATH=src $(PYTHON) -m gpt_model.benchmark --steps 20 --batch-size 8

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ src/**/__pycache__ tests/__pycache__
