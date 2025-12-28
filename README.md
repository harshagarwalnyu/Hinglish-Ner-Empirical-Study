# Fine-Tuning vs. In-Context Learning for Hinglish NER: A Comprehensive Empirical Study

**Author:** Harsh Agarwal  
**Institution:** New York University  
**Contact:** ha2957@nyu.edu

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📄 Research Paper

**[Read the Full Report (PDF)](./nlp_final_project.pdf)**

This repository contains the implementation, datasets, and benchmarking results for a comparative study on Named Entity Recognition (NER) for code-mixed Hinglish (Hindi-English) text. We evaluate fine-tuned transformer models against state-of-the-art Large Language Models (LLMs) using zero-shot prompting.

---

## 🧠 Overview

Can carefully crafted zero-shot prompts delivered to an off-the-shelf LLM outperform expensive, task-specific fine-tuning for specialized tasks like Hinglish NER? 

This study investigates this tension by benchmarking fine-tuned multilingual models (**XLM-RoBERTa** and **mBERT**) against **GPT-4o**, **LLaMA 3.3 70B**, and **LLaMA 3.1 8B**.

**Key Findings:**
- **Zero-Shot LLaMA Wins:** LLaMA 3.1 8B achieved **95.7% accuracy** (0.97 Weighted F1), outperforming fine-tuned XLM-RoBERTa (**89.7%**) by 6 percentage points[cite: 2594, 2845].
- **GPT-4o Failure:** GPT-4o failed dramatically on this task, achieving only **40.4% accuracy** due to extreme under-prediction (missing 82-88% of entities)[cite: 2637, 2721].
- **Efficient Architecture:** The smaller LLaMA 3.1 8B slightly outperformed the 70B variant, suggesting architecture matters more than parameter count for code-mixed NER[cite: 2638, 2850].
- **LPU Acceleration:** By utilizing the **Groq API**, we achieved high-performance inference speeds far exceeding traditional GPU deployments [cite: 2704-2706].

**Dataset:** COMI-LINGUA (Hinglish subset: 18,330 examples)
**Entity Types:** PER, ORG, LOC, DATE, TIME, HASHTAG, MENTION
---
## My Contributions
As a lead researcher on this project, I was specifically responsible for:
* **LLM Integration:** Managed the complete integration with the **Groq API** to enable LPU-accelerated inference for LLaMA models.
* **Prompt Engineering:** Designed and optimized the zero-shot prompting strategy that enabled LLaMA to achieve near-perfect precision/recall (98-99%) on core entities[cite: 2823, 2923].
* **Benchmarking Pipeline:** Developed the stratified sampling and evaluation scripts used to compare LLM outputs against fine-tuned model baselines [cite: 2691-2692].
---
## Methodology
### Model Fine-Tuning
* **Base Models:** XLM-RoBERTa (110M) and mBERT (170M) [cite: 2685-2686].
* **Training:** 5-fold cross-validation on 12,151 training examples using a flat labeling scheme [cite: 2660-2665].
* **Hardware:** CPU-based training on MacBook Pro using Hugging Face Transformers[cite: 2959, 2970].
### Zero-Shot LLM Evaluation
* **Models:** GPT-4o, LLaMA 3.3 70B, and LLaMA 3.1 8B[cite: 2693].
* **Infrastructure:** Groq API for LLaMA models to ensure low latency and high throughput [cite: 2704-2708].
* **Strategy:** Zero-shot JSON array prediction without in-context examples to isolate raw model capabilities [cite: 2710-2713].
---
## Results
### Overall Performance (NER Accuracy)
| Model | Accuracy | Macro F1 | Weighted F1 | Evaluation Split |
|-------|----------|----------|-------------|------------------|
| **LLaMA 3.1 8B** | **95.7%** | 0.68* | **0.97** | 100-sample subset |
| **LLaMA 3.3 70B** | 94.8% | **0.95** | 0.95 | 100-sample subset |
| XLM-RoBERTa (Fine-tuned) | 89.7% | 0.91 | 0.90 | Full Test Set |
| mBERT (Fine-tuned) | 89.0% | 0.89 | 0.89 | Full Test Set |
| GPT-4o | 40.4% | 0.32 | 0.35 | 100-sample subset |

*\*Low Macro F1 for LLaMA 8B is an artifact of the small evaluation slice where rare classes (e.g., HASHTAG) were absent*

---
## Quick Start
### Installation
```bash
git clone [https://github.com/yourusername/hinglish-ner-empirical-study.git](https://github.com/yourusername/hinglish-ner-empirical-study.git)
cd hinglish-ner-empirical-study
pip install -r requirements.txt
```
### Fine-Tuning
```bash
python src/train_flat_ner.py --model xlm-roberta-base --epochs 10
```
### Evaluation (Requires Groq API key)
```bash
python src/predict_flat_ner.py --model llama-3.1-8b-instant --api_key YOUR_GROQ_KEY
```
---
## Repo Structure
```
hinglish-ner-empirical-study/
├── data/      
├── src/
│   ├── data_prep.py   
│   ├── train_flat_ner.py 
│   └── predict_flat_ner.py
├── scripts/              
├── nlp_final_project.pdf 
├── requirements.txt
├── LICENSE
└── README.md
```
---
## Tech Stack
- **Models:** Hugging Face Transformers (mBERT, XLM-RoBERTa)
- **Framework:** PyTorch
- **Evaluation:** seqeval
- **Data Processing:** Hugging Face Datasets
- **Training:** AdamW optimizer, early stopping, gradient clipping
---
## Future Work
* Implement LoRA/PEFT for parameter-efficient fine-tuning
* Explore few-shot learning with GPT-4o for direct comparison
* Add token-level script identification features
* Expand to other code-mixed language pairs
* Deploy as production API endpoint
---
## Citation
If you use this work, please cite:
```bibtex
@article{agarwal2025hinglishner,
  author = {Karthik, Akshith and Mukherjee, Ashmit and Agarwal, Harsh and Julka, Lovnish},
  title = {Fine-Tuning vs In-Context Learning for Hinglish Named Entity Recognition},
  year = {2025},
  institution = {New York University}
}
```
---
## Team
This research was a collaborative effort. I would like to credit my teammates for their invaluable contributions:
* Akshith Karthik & Ashmit Mukherjee: Implementation of the fine-tuning pipeline
* Lovnish Julka: Detailed error analysis and qualitative discussion

Special thanks to the creators of the COMI-LINGUA dataset

---
## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details
