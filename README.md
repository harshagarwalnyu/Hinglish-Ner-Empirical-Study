# Hinglish NER

This project fine-tunes transformer models (like XLM-RoBERTa and mBERT) to perform Named Entity Recognition (NER) on Hinglish (Hindi-English code-mixed) text. It handles data preprocessing, model training, and evaluation for identifying entities such as Persons, Organizations, and Locations in mixed-script data.

## Quick Start

1.  **Clone and Install:**
    ```bash
    git clone github.com/harshagarwalnyu/hinglish-ner-empirical-study
    cd hinglish-ner-empirical-study
    make install
    ```

2.  **Prepare Data:**
    You need a `data/raw` folder containing your JSONL files (or `train.jsonl`, `dev.jsonl`, `test.jsonl`).
    ```bash
    # Preprocess raw data into Hugging Face dataset format
    make prep
    ```

3.  **Train:**
    ```bash
    # Fine-tune XLM-RoBERTa
    make train
    ```

4.  **Predict/Evaluate:**
    ```bash
    # Generate predictions on the test set
    make predict
    ```

## Key Folders

*   `/src` - Core logic for data prep (`data_prep.py`), training (`train_flat_ner.py`), and prediction (`predict_flat_ner.py`).
*   `/scripts` - Helper scripts for things like deployment and stats.
*   `/data` - Expected location for input (`raw`) and output (`processed`) data.

## Known Issues

*   **Env Variables:** No `.env` file is required for local runs, but `scripts/remote_deploy.sh` might expect specific remote environments.
