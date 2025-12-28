# Hinglish NER

This project fine-tunes transformer models (like XLM-RoBERTa and mBERT) to perform Named Entity Recognition (NER) on Hinglish (Hindi-English code-mixed) text. It handles data preprocessing, model training, and evaluation for identifying entities such as Persons, Organizations, and Locations in mixed-script data.

## Quick Start

1.  **Clone and Install:**
    ```bash
    git clone <repo_url>
    cd <repo_name>
    pip install -r requirements.txt
    ```

2.  **Prepare Data:**
    You need a `data/raw` folder containing your JSONL files (or `train.jsonl`, `dev.jsonl`, `test.jsonl`).
    ```bash
    # Preprocess raw data into Hugging Face dataset format
    python src/data_prep.py --input data/raw --output data/processed --model xlm-roberta-base
    ```

3.  **Train:**
    ```bash
    # Fine-tune XLM-RoBERTa
    python -m src.train_flat_ner --model_name xlm-roberta-base --data_dir data/processed --output_dir outputs/xlmr
    ```

4.  **Predict/Evaluate:**
    ```bash
    # Generate predictions on the test set
    python -m src.predict_flat_ner --model_dir outputs/xlmr --split test --out_path preds/test_preds.jsonl
    ```

## Key Folders

*   `/src` - Core logic for data prep (`data_prep.py`), training (`train_flat_ner.py`), and prediction (`predict_flat_ner.py`).
*   `/scripts` - Helper scripts for things like deployment and stats, though some are currently out of sync with `src`.
*   `/data` - Expected location for input (`raw`) and output (`processed`) data.

## Known Issues

*   **Makefile Broken:** The `makefile` contains several broken targets (`train`, `evaluate`, `eval-test`) that reference non-existent files (like `src/train.py`) or incorrect paths (looking for `scripts/eval_flat.py` when it's actually in `src/`). It also uses a hardcoded Python path (`/opt/anaconda3/bin/python`). Stick to the direct Python commands listed above.
*   **Env Variables:** No `.env` file is required for local runs, but `scripts/remote_deploy.sh` might expect specific remote environments.
