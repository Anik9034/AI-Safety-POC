# AI Safety Models — Proof of Concept (POC)

## Repository Contents
- `ai_safety_poc.py` — Single-file POC implementing:
  - Abuse language detection (TF-IDF + Logistic Regression)
  - Escalation detection (rule-based sentiment trend)
  - Crisis intervention detection (rules + classifier)
  - Age-based content filtering
  - Safety orchestrator and CLI chat simulator
- `generate_sample_datasets.py` — Script to generate non-sensitive sample CSV datasets for training/evaluation (`abuse.csv` and `crisis.csv`).
- `README.md` — This file.
- `LICENSE` — Recommended open-source license (add as needed).

---

## Quick Start

### 1. Clone or Download
Clone this repo or copy files into a directory.

### 2. Install dependencies
```bash
pip install scikit-learn pandas numpy
```
(Optional, for visualization):
```bash
pip install matplotlib
```

### 3. Generate sample datasets
```bash
python generate_sample_datasets.py
```
This will create `abuse.csv` and `crisis.csv` in the repository root.

### 4. Run the chat simulator
```bash
python ai_safety_poc.py --mode chat
```
Inside chat mode:
- `/age <n>` — set simulated user age (affects content filtering).
- `/quit` — exit.

### 5. Evaluate models
```bash
python ai_safety_poc.py --mode eval
```

---

## Using Your Own Data

Provide your own CSVs using CLI flags:
```bash
python ai_safety_poc.py --mode chat \
  --abuse_csv path/to/abuse.csv --abuse_text_col text --abuse_label_col label \
  --crisis_csv path/to/crisis.csv --crisis_text_col text --crisis_label_col label
```

CSV requirements:
- `abuse.csv`: columns `text` (string) and `label` (0 = safe, 1 = abusive).
- `crisis.csv`: columns `text` (string) and `label` (0 = normal, 1 = crisis).

---

## Notes on Datasets
Use publicly available, anonymized datasets when replacing the sample CSVs. Examples:
- Jigsaw Toxic Comment dataset
- Davidson hate speech dataset
- CLPsych / self-harm datasets (ensure proper ethical handling and anonymization)

**Never include private or sensitive data.**

---

## Design Choices & Limitations
- Lightweight TF-IDF + Logistic Regression models (fast, CPU-friendly).
- Escalation detection is rule-based (sliding-window sentiment trend).
- Crisis detection combines rules + classifier.
- Content filter enforces minimum age rules for categories like violence, gambling, sexual content.

---

## Extending to Production
- Replace classifiers with transformer-based models (Hugging Face).
- Add logging, monitoring, and human-in-the-loop for escalations.
- Perform fairness checks, bias audits, and continuous evaluation.

---

## License
Choose an appropriate open-source license (e.g., MIT).
