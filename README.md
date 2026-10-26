# Abstain-RAG: Confidence-Aware Question Answering for Technical Support

An entity-gated, confidence-aware Retrieval-Augmented Generation (RAG) system for technical support question answering evaluated on the **IBM TechQA** dataset.

Unlike standard RAG architectures that force generation on every inquiry, **Abstain-RAG** evaluates context sufficiency and verifies technical identifiers before generating a response. If evidence is lacking or key technical identifiers are missing, the system safely **abstains** rather than confabulating unsupported fixes.

---

## 🌟 Key Features

1. **Deterministic Entity Hard Gate:** Extracts high-precision technical identifiers (`ERROR_CODE`, `APAR`, `CVE`, `RETCODE`) using an ordered regex finite state grammar. If a cited identifier is missing from retrieved context, the system trips an immediate abstention override.
2. **Multi-Signal Confidence Calibration:** Combines retrieval similarity margins ($\mathit{gap} = s_{(1)} - s_{(5)}$), zero-shot context sufficiency scores from a local LLM judge (`llama3.2:3b`), and entity gate flags via regularized logistic regression.
3. **Strictly Grounded Answer Synthesis:** When context is sufficient, `llama3.2:3b` generates structured, bulleted diagnostic findings and recommended steps with mandatory `[DOC_ID]` citations.
4. **100% Free & Local Execution:** Runs completely on consumer hardware (<8 GB RAM) using ChromaDB, Sentence-Transformers, and Ollama. No paid APIs or external network calls required.
5. **Interactive Streamlit Dashboard:** Complete UI supporting live queries, side-by-side comparisons against naive "always-answer" RAG, and live evaluation curve visualization.

---

## 📁 Repository Structure

```
├── .gitignore               # Ignores virtualenvs, caches, and large corpus dumps
├── README.md                # Project documentation
└── techqa-rag/              # Core codebase
    ├── app.py               # Interactive Streamlit dashboard
    ├── retrieve.py          # BGE-small dense search & candidate filtering
    ├── entity_ruler.py      # Domain regex patterns for IBM technical identifiers
    ├── entity_stats.py      # Entity extraction & span-overlap resolution
    ├── entity_gate.py       # Deterministic entity hard gate logic
    ├── judge.py             # Zero-shot LLM context sufficiency judge
    ├── generate.py          # Grounded technical answer generator with citations
    ├── combine.py           # Multi-signal logistic regression calibration
    ├── bootstrap.py         # Statistical bootstrap significance testing
    ├── eval_retrieval.py    # MRR and Recall@k evaluation
    ├── eval_faithfulness.py # Claim-level atomic entailment audit
    ├── eval_validation.py   # Master evaluation summary generator
    ├── build_corpus.py      # Corpus sampling from TechQA splits
    ├── chunk_docs.py        # Sentence-boundary text chunker with title prefix
    ├── build_index.py       # ChromaDB embedding & vector indexing
    ├── test_setup.py        # Environment & dependency verification
    └── data/                # Sample questions, metadata, and evaluation results
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- **Python 3.10+**
- **Ollama** installed with `llama3.2:3b`:
  ```bash
  ollama pull llama3.2:3b
  ollama serve
  ```

### 2. Environment Setup
```bash
# Clone the repository
git clone <YOUR_REPO_URL>
cd nlp-proj

# Navigate to the project directory and create a virtual environment
cd techqa-rag
python3 -m venv venv
source venv/bin/activate

# Install required dependencies
pip install sentence-transformers chromadb spacy ollama scikit-learn streamlit pandas
python -m spacy download en_core_web_sm
```

### 3. Verify Setup
```bash
python test_setup.py
```

### 4. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

---

## 🧪 Running Evaluations

All evaluation scripts can be executed directly from inside `techqa-rag/` with the virtual environment activated:

```bash
cd techqa-rag
source venv/bin/activate

# 1. Run Retrieval Evaluation (Dense vs. Entity-Boosted)
python eval_retrieval.py

# 2. Re-compute Multi-Signal Classifier Cross-Validation
python combine.py

# 3. Run Bootstrap Significance Analysis
python bootstrap.py

# 4. Run Claim-Level Faithfulness & Hallucination Audit
python eval_faithfulness.py

# 5. Export Master Metrics Summary
python eval_validation.py
```

---

## 📊 Summary of Experimental Results

| Dimension | Metric | Score / Finding |
|---|---|---|
| **Retrieval** | Dense (`bge-small-en-v1.5`) | **MRR@10: 0.584**, Recall@1: 50.7%, Recall@10: 81.3% |
| | + Lexical Entity Boost | MRR@10: 0.561 *(Explicit boosting degrades dense retrieval)* |
| **Abstention Signals** | LLM Sufficiency Judge alone | AUC: $0.536 \pm 0.014$ *(Overconfident on unanswerable queries)* |
| | Retrieval Margin Gap alone | AUC: $0.611 \pm 0.007$ |
| | **Full Ensemble (+ Entity Gate)** | **AUC: 0.648 ± 0.011** *(Highest discriminative separation)* |
| **Entity Gate** | Precision on Abstention | **88.9%** (8 of 9 tripped queries were ground truth unanswerable) |
| **Groundedness** | Naive Baseline (Always Answers) | 0.0% Faithfulness on unanswerable queries (100% hallucinated) |
| | Abstain-RAG | Prevents all ungrounded claims on unanswerable queries |

---

## 📜 License
This project is open-source under the Apache 2.0 / CDLA Permissive License.
