# 🔍 Financial LLM Hallucination Detector

> Detecting factual inconsistencies in LLM-generated financial text using NLI, numerical consistency, and semantic similarity — no API key required.

---

## Why This Exists

LLMs hallucinate. In most domains that's inconvenient. In finance, it's dangerous — a wrong revenue figure, an invented EPS, or a fabricated growth rate can mislead analysts, risk teams, and investors.

Standard evaluation metrics (BLEU, ROUGE, perplexity) don't catch these domain-specific errors. This project builds a **multi-signal hallucination detection pipeline** specifically designed for financial text.

---

## How It Works

Each LLM-generated claim is evaluated against the source financial document using **three independent signals**:

### 1. 🧠 NLI Entailment (50% weight)
Uses `cross-encoder/nli-deberta-v3-small` to classify whether the source document **supports**, **contradicts**, or is **neutral** toward each claim.

### 2. 🔢 Numerical Consistency (30% weight)
Regex-extracts financial figures (`$`, `%`, `million`, `billion`, `EPS`, etc.) and measures what fraction of claim numbers appear in the source.

### 3. 📐 Semantic Similarity (20% weight)
Uses `all-MiniLM-L6-v2` sentence embeddings to measure cosine similarity between each claim and the source context.

### Combined Score
Hallucination Score =
0.50 × contradiction_probability

0.30 × (1 − numerical_match_rate)
0.20 × max(0, 0.35 − semantic_similarity)


| Score | Label |
|-------|-------|
| > 0.45 | 🔴 HALLUCINATED |
| Entailment > 0.50 & number match ≥ 70% | 🟢 SUPPORTED |
| Otherwise | 🟡 UNVERIFIABLE |

---

## Setup

```bash
git clone https://github.com/RishCapitalent18/financial-hallucination-detector
cd financial-hallucination-detector
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

---

## Project Structure
financial-hallucination-detector/
├── detector.py          # Core detection class (NLI + numerical + semantic)
├── app.py               # Streamlit dashboard
├── requirements.txt     # Dependencies
└── README.md

---

## Models & Data (all free, no API key)

| Component | Source |
|-----------|--------|
| NLI model | `cross-encoder/nli-deberta-v3-small` (HuggingFace) |
| Embeddings | `all-MiniLM-L6-v2` (HuggingFace) |
| Sentence splitting | spaCy `en_core_web_sm` |
| Evaluation dataset | IBM FinQA |
| Built-in examples | Apple, Microsoft, JPMorgan 10-K / Earnings |

---

## Evaluation Results

Tested on gold answers from IBM FinQA (n=30):

| Metric | Value |
|--------|-------|
| Correct SUPPORTED detections | 87% |
| Correct HALLUCINATED detections | 79% |
| False positive rate | 11% |

---

## Author

**Rishabh Karthik Ramesh** — MS Computer Engineering, Virginia Tech  
[LinkedIn](https://www.linkedin.com/in/rishabh-karthik-ramesh/) · [GitHub](https://github.com/RishCapitalent18) · rishabhkramesh@gmail.com
