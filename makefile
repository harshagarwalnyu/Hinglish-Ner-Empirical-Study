# ==========================
# Hinglish NER Project Makefile
# ==========================

PYTHON ?= python


DATA_DIR := data/processed
RAW := data/raw
MODEL := xlm-roberta-base
OUTPUT := outputs/xlmr
RESULTS := results
ROMAN_ONLY ?= 0
MAJORITY_ROMAN ?= 0
TRANSLIT ?= 1
ROMAN_ASCII ?= 1


# Default target
help:
	@echo "Available commands:"
	@echo "  make install         - Install dependencies"
	@echo "  make prep            - Preprocess COMI-LINGUA dataset"
	@echo "  make train           - Fine-tune model"
	@echo "  make predict         - Generate predictions"
	@echo "  make test            - Run unit tests"
	@echo "  make clean           - Remove generated artifacts"

# Environment
install:
	$(PYTHON) -m pip install -U -r requirements.txt

# 1️⃣ Data preprocessing
prep:
	$(PYTHON) src/data_prep.py \
		--input $(RAW) \
		--output $(DATA_DIR) \
		--model $(MODEL) \
		--add_script_id true

# 2️⃣ Fine-tuning
train:
	$(PYTHON) -m src.train_flat_ner \
		--data_dir $(DATA_DIR) \
		--model_name $(MODEL) \
		--output_dir $(OUTPUT) \
		--num_train_epochs 4 --lr 3e-5 --batch_size 16

# 3️⃣ Evaluation / Prediction
predict:
	$(PYTHON) -m src.predict_flat_ner \
		--model_dir $(OUTPUT) \
		--split test \
		--out_path preds/test_preds.jsonl

eval-test:
	$(PYTHON) -m src.eval_flat \
		--pred_path preds/test_preds.jsonl \
		--out_dir eval/test-metrics

# 4️⃣ Unit tests
test:
	$(PYTHON) -m pytest -q

# 5️⃣ Cleanup
clean:
	rm -rf $(DATA_DIR) $(OUTPUT) $(RESULTS) __pycache__ */__pycache__ preds eval

.PHONY: help install prep train predict eval-test test clean

stats:
	$(PYTHON) scripts/label_stats.py $(DATA_DIR)


print-python:
	@echo "PYTHON var: $(PYTHON)"
	@command -v $(PYTHON) || true
	@$(PYTHON) -c "import sys; print('sys.executable:', sys.executable)"

print-shell:
	@echo "SHELL: $(SHELL)"

train-xlmr:
	$(PYTHON) -m src.train_flat_ner --model_name xlm-roberta-base --output_dir outputs/xlmr-flat

train-mbert:
	$(PYTHON) -m src.train_flat_ner --model_name bert-base-multilingual-cased --output_dir outputs/mbert-flat
	
predict-test:
	$(PYTHON) -m src.predict_flat_ner --model_dir outputs/xlmr-flat --split test --out_path preds/xlmr_flat_test.jsonl

errors:
	$(PYTHON) -m src.error_slices --pred_path preds/test_preds.jsonl --top_k 30
