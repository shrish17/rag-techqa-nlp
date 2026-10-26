# Comprehensive Architecture and Codebase Reference: Abstain-RAG

## Executive Summary & System Philosophy

Standard Retrieval-Augmented Generation (RAG) architectures operate under an "always-answer" paradigm: given a user query, top-$k$ passages are retrieved from a vector database and passed into the generation prompt of a Large Language Model (LLM). In enterprise and mission-critical domains—such as enterprise technical support—this paradigm is dangerous. When retrieved context does not contain the answer, modern LLMs routinely confabulate plausible-sounding diagnostic steps, non-existent configuration parameters, or fictitious error resolutions. In production IT infrastructure, a confident wrong command or an erroneous patch application causes downtime and security regressions.

**Abstain-RAG** is a confidence-aware, entity-gated question answering system evaluated on the **IBM TechQA** dataset. Its core contribution is an abstention layer that decides whether to answer or refuse before generation takes place. The decision is formed by combining three complementary signals:
1. **Retrieval Margin Signal**: Relative score gap between top candidate passages and tail candidates.
2. **LLM Sufficiency Judge**: Zero-shot context evaluation using a local 3B parameter model (`llama3.2:3b`).
3. **Deterministic Entity Hard Gate**: Token-level syntax matching using regex patterns for domain entities (error codes, APAR IDs, CVE numbers, return codes).

All components run locally on consumer hardware without external API dependencies or GPU acceleration.

---

## High-Level Architecture & End-to-End Execution Flow

```
                                      [ Incoming Support Query ]
                                                  │
                 ┌────────────────────────────────┴────────────────────────────────┐
                 ▼                                                                 ▼
      [ Stage 1: Dense Retrieval ]                                    [ Stage 2: Entity Extraction ]
       BAAI/bge-small-en-v1.5 Embedding                                Multi-label Regex EntityRuler
       ChromaDB Cosine Nearest Neighbors                              (ERROR_CODE, APAR, CVE, RETCODE)
                 │                                                                 │
                 ▼                                                                 ▼
       Top-k Technote Chunks                                              Extracted Query Tokens
                 │                                                                 │
                 └────────────────────────────────┬────────────────────────────────┘
                                                  ▼
                                    [ Stage 3: Feature Synthesis ]
                                    • top1: Max Cosine Similarity
                                    • gap: top1 - top5 Similarity
                                    • missing_ents: Query Tokens not in Context
                                    • is_gated: (high_ents > 0) AND (missing_ents > 0)
                                                  │
                                                  ▼
                                    [ Stage 4: LLM Sufficiency Judge ]
                                     llama3.2:3b Context Analysis
                                     Zero-Shot Sufficiency Score (0–100)
                                                  │
                                                  ▼
                                    [ Stage 5: Calibrated Classifier ]
                                     StandardScaler + Logistic Regression
                                     P(Answerable | conf, gap, is_gated)
                                                  │
                                 ┌────────────────┴────────────────┐
                                 ▼                                 ▼
                    [ Final Probability < τ ]         [ Final Probability ≥ τ ]
                    [ or is_gated == True   ]         [ and is_gated == False ]
                                 │                                 │
                                 ▼                                 ▼
                         [ VERDICT: ABSTAIN ]              [ VERDICT: ANSWER ]
                       Structured Safe Refusal            Strict Grounded Generation
                       Zero Hallucinations                In-context Technical Resolution
                                                          Mandatory Technote Citations
```

---

## Detailed Code File Specifications

Below is an exhaustive breakdown of every Python file in the repository, explaining its purpose, algorithmic design, input/output contracts, and internal mechanics.

---

### 1. `stream_extract.py`
- **Location**: `techqa-rag/stream_extract.py`
- **Role in Pipeline**: Data Ingestion & Extraction (Stage 0).
- **Why It Exists**: The official IBM TechQA tarball (`TechQA.tar.gz`) hosted on HuggingFace is large (~1.5GB compressed, extracting to multiple gigabytes). Attempting to unpack the full archive on a memory-constrained machine causes out-of-memory errors or disk exhaustion. Crucially, the full archive contains the raw 800,000-document dump, whereas TechQA evaluation tasks evaluate retrieval over the 50 candidate Technotes annotated per question.
- **Detailed Mechanics**:
  - Establishes a streaming HTTP GET request (`requests.get(URL, stream=True)`) to HuggingFace.
  - Wraps the raw byte stream directly into Python’s `tarfile.open(fileobj=r.raw, mode="r|gz")`.
  - Iterates over each member entry `m` without writing the global tarball to disk.
  - Implements size filtering: inspects `m.size`. Any corpus dump member exceeding `MAX_MB = 800` is bypassed with a `SKIP` log.
  - Targeted members (`training_Q_A.json`, `dev_Q_A.json`, `training_dev_technotes.json`) are extracted directly in $1\text{ MB}$ stream blocks (`f.read(1 << 20)`) to the local `data/` directory.

---

### 2. `probe_data.py` & `probe2.py`
- **Location**: `techqa-rag/probe_data.py`, `techqa-rag/probe2.py`
- **Role in Pipeline**: Source Integrity & Repository Auditing.
- **Why They Exist**: TechQA exists across multiple HuggingFace repository mirrors (`PrimeQA/TechQA`, `rojagtap/techqa`). Differences in split naming, token serialization, and nested JSON schemas require runtime inspection before building loaders.
- **Detailed Mechanics**:
  - `probe_data.py` attempts dynamic loading across candidate repository IDs via HuggingFace’s `datasets.load_dataset()`, trapping `FileNotFoundError` and `SchemaInferenceError`.
  - `probe2.py` uses `huggingface_hub.list_repo_files(repo, repo_type="dataset")` to audit remote file trees, verifying whether pre-extracted JSON dictionaries or raw `.tar.gz` archives are provided.

---

### 3. `inspect_data.py`
- **Location**: `techqa-rag/inspect_data.py`
- **Role in Pipeline**: Exploratory Data Analysis & Schema Verification.
- **Why It Exists**: Confirms the empirical properties of IBM TechQA questions and documents:
  - Verifies the answerability distribution in `training_Q_A.json` and `dev_Q_A.json`.
  - Inspects document metadata fields (`title`, `metadata.productName`, `text`).
- **Detailed Mechanics**:
  - Loads QA splits and tallies class labels using `collections.Counter(q["ANSWERABLE"] for q in qa)`.
  - Confirms each question contains an exact list of candidate IDs under key `DOC_IDS` (averaging 50 candidate documents per query).
  - Inspects `training_dev_technotes.json` (278 MB) to establish document length distributions and dictionary key mappings.

---

### 4. `build_corpus.py`
- **Location**: `techqa-rag/build_corpus.py`
- **Role in Pipeline**: Balanced Corpus & Dev Set Extraction.
- **Why It Exists**: Running inference (dense embedding + 3B LLM judgment) across all 310 dev questions and 800K documents on a local laptop is computationally prohibitive. `build_corpus.py` creates a balanced, representative experimental development split.
- **Detailed Mechanics**:
  - Sets seed: `random.seed(42)`.
  - Loads `data/dev_Q_A.json` (310 instances).
  - Partitions queries into answerable (`ANSWERABLE == 'Y'`) and unanswerable (`ANSWERABLE == 'N'`).
  - Samples an exact 50/50 balance: $N_{\text{ans}} = 75$ and $N_{\text{unans}} = 75$, resulting in $N = 150$ dev instances (`dev_sample.json`).
  - Aggregates all Technote IDs required by these 150 instances from their respective `DOC_IDS` lists.
  - Filters `training_dev_technotes.json` down to the exact candidate documents referenced by this dev cohort (`dev_corpus.json`), saving 6,498 Technotes while preserving gold document presence.
  - Analyzes document character lengths: reports median, 90th percentile, and maximum lengths to inform downstream chunking parameters.

---

### 5. `chunk_docs.py`
- **Location**: `techqa-rag/chunk_docs.py`
- **Role in Pipeline**: Document Segmentation & Preprocessing.
- **Why It Exists**: Raw IBM Technotes range from brief announcements to 60,000-character troubleshooting dumps. Transformer embedding backbones (`bge-small-en-v1.5`) impose a 512-token context window; text exceeding this length is truncated.
- **Detailed Mechanics**:
  - `clean(text)`: Regular-expression filters strip HTML link artifacts, markdown citation brackets (`re.sub(r"\[\s*(?:https?://|/)[^\]]*\]", " ", t)`), and bare HTTP URLs. It also normalizes whitespace and excessive newlines.
  - Implements sliding-window chunking:
    - Target chunk size: $\text{CHUNK\_CHARS} = 2000$ (approx. 500 tokens).
    - Window overlap: $\text{OVERLAP} = 400$ characters (approx. 100 tokens).
    - Hard ceiling: $\text{MAX\_DOC} = 60000$ characters.
  - Boundary Preference: Rather than slicing words arbitrarily, the splitter searches backwards within the second half of the chunk window for structural boundaries using `sep in ("\n\n", "\n", ". ")`.
  - Title Injection: Prepends `"{title}\n\n"` to every chunk body. This ensures document context remains semantically accessible even in deep text segments.
  - Emits `data/chunks.json` (15,365 chunks across the 6,498 documents).

---

### 6. `entity_ruler.py`
- **Location**: `techqa-rag/entity_ruler.py`
- **Role in Pipeline**: Domain-Specific Named Entity Recognition Engine.
- **Why It Exists**: IBM support queries are rich in alphanumeric identifiers: error codes, bug identifiers, CVE security bulletins, and release designations. General-purpose statistical NER models (such as spaCy’s default `en_core_web_sm`) misclassify these as generic organizations or numbers. Custom pattern extraction provides reliable parsing without requiring manual model training.
- **Detailed Mechanics**:
  - Compiles regular expression patterns for six technical categories:
    - `ERROR_CODE`: IBM/DB2 error codes (e.g., `SQL0803N`, `CEE0374C`, `DFHTS0001` via `\b[A-Z]{2,5}\d{3,5}[A-Z]?\b`).
    - `CVE`: Common Vulnerabilities and Exposures IDs (`\bCVE-\d{4}-\d{4,7}\b`).
    - `APAR`: IBM Authorized Problem Analysis Report identifiers (`\b(?:PI|PM|PK|IV|IT|IJ|LI)\d{5,6}\b`).
    - `VERSION`: Dot-separated release versions (`\b\d+(?:\.\d+){1,3}\b`).
    - `FIXPACK`: IBM maintenance packages (`\b(?:FP\d+|Fix\s?Pack\s?\d+|iFix\s?\d+|IF\d{3,4})\b`).
    - `RETCODE`: Diagnostic return codes (`\b(?:RC|rc|return code)[= ]?-?\d{1,5}\b`).
  - `extract(text)`: Scans input text and returns a dictionary mapping entity categories to lists of unique extracted tokens.
  - Standalone verification audits coverage over 2,000 random corpus chunks.

---

### 7. `entity_stats.py`
- **Location**: `techqa-rag/entity_stats.py`
- **Role in Pipeline**: Priority-Ordered Token Normalization & Corpus Document Frequency (`DF`).
- **Why It Exists**: Ambiguities exist across technical regular expressions (e.g., an IP address like `10.1.2.3` overlaps with version numbers like `10.1.2.3`). Overlapping matches must be resolved deterministically, and entity document frequencies must be computed across the corpus for downstream IDF calculations.
- **Detailed Mechanics**:
  - Compiles an ordered pattern hierarchy: `CVE` $\rightarrow$ `APAR` $\rightarrow$ `FIXPACK` $\rightarrow$ `RETCODE` $\rightarrow$ `ERROR_CODE` $\rightarrow$ `IPADDR` $\rightarrow$ `VERSION`.
  - Non-overlapping resolution: Tracks character index spans in a list `taken = [(start, end)]`. A candidate match is discarded if its character boundaries intersect any span claimed by a higher-priority pattern.
  - In main execution, scans all 15,365 chunks in `data/chunks.json`, computing term document frequencies into `data/entity_df.json`.

---

### 8. `check_qmatch.py` & `check_qmatch2.py`
- **Location**: `techqa-rag/check_qmatch.py`, `techqa-rag/check_qmatch2.py`
- **Role in Pipeline**: Retrieval Feasibility & Entity Overlap Diagnostics.
- **Why They Exist**: Evaluates whether named entities present in a query also appear in the annotated gold document. If queries and gold documents share few entities, lexical boosting cannot aid retrieval.
- **Detailed Mechanics**:
  - Groups corpus chunks by their parent document identifier `doc_id`.
  - For each answerable question in `dev_sample.json`, extracts query entities $Q_e$ and compares them to gold document entities $G_e$.
  - `check_qmatch2.py` isolates high-precision tokens (`ERROR_CODE`, `APAR`, `CVE`, `RETCODE`) from generic version tokens, demonstrating that when a query includes an explicit error code or APAR, overlap with the ground-truth document is strong.

---

### 9. `build_index.py`
- **Location**: `techqa-rag/build_index.py`
- **Role in Pipeline**: Vector Indexing & Database Construction.
- **Why It Exists**: Creates the vector database that serves as the retrieval engine. Generates dense embeddings for all chunked documents and saves them to disk alongside chunk-level entity metadata.
- **Detailed Mechanics**:
  - Initializes `SentenceTransformer("BAAI/bge-small-en-v1.5")`.
  - Iterates over `data/chunks.json`, executing `entity_stats.extract(c["text"])` to extract domain tokens.
  - Normalizes chunk entity sets and compiles a global document frequency table (`data/df.json`).
  - Batch-encodes all 15,365 chunk texts with normalized embeddings ($L_2$ norm):
    $$\mathbf{v} = \frac{f_{\text{enc}}(x)}{\|f_{\text{enc}}(x)\|_2}, \quad \mathbf{v} \in \mathbb{R}^{384}$$
  - Connects to ChromaDB via `chromadb.PersistentClient(path="data/chroma")`.
  - Configures cosine distance space (`metadata={"hnsw:space": "cosine"}`).
  - Batches chunk insertion ($B = 2000$) storing text vectors, chunk IDs, and metadata dictionaries (`doc_id`, `title`, `product`, and pipe-delimited `entities`).

---

### 10. `retrieve.py`
- **Location**: `techqa-rag/retrieve.py`
- **Role in Pipeline**: Core Dense & Hybrid Retrieval Engine.
- **Why It Exists**: Exposes search functionality for the live application and evaluation harnesses. Implements candidate-set filtering and optional IDF-weighted entity boosting.
- **Detailed Mechanics**:
  - Singleton pattern: Initializes and caches `BAAI/bge-small-en-v1.5` in global memory.
  - BGE Search Asymmetry: Prepends the mandatory BGE retrieval instruction prefix to queries:
    `"Represent this sentence for searching relevant passages: "`
  - Metadata Scoping: Uses ChromaDB’s `$in` operator (`where={"doc_id": {"$in": list(doc_ids)}}`) to restrict search to the question's 50 candidate Technotes.
  - Scoring & Lexical Boosting: Converts Chroma cosine distance to similarity:
    $$S_{\text{dense}} = 1.0 - \text{distance}$$
  - Hybrid scoring option:
    $$S_{\text{final}} = S_{\text{dense}} + \beta \sum_{t \in Q_e \cap C_e} w_t \cdot \text{IDF}(t)$$
    where $\text{IDF}(t) = \ln\left(\frac{N}{1 + \text{DF}(t)}\right)$, with weights $w_t = 1.0$ for high-precision entities (`ERROR_CODE`, `CVE`, `APAR`) and $w_t = 0.3$ for versions/fixpacks.

---

### 11. `eval_retrieval.py`, `eval_retrieval2.py`, `eval_open.py`
- **Location**: `techqa-rag/eval_retrieval.py`, `techqa-rag/eval_retrieval2.py`, `techqa-rag/eval_open.py`
- **Role in Pipeline**: Retrieval Evaluation & Ablation Suite.
- **Why They Exist**: Measures retrieval performance across answerable questions using standard information retrieval metrics.
- **Detailed Mechanics**:
  - `eval_retrieval.py`: Sweeps boost parameter $\beta \in [0.0, 0.05, 0.15]$ across answerable dev questions, tracking rank $r$ of the gold document across top-$k$ returned chunks ($k \le 10$).
  - Computes Mean Reciprocal Rank (MRR) and Recall@$k$:
    $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}, \quad \text{Recall}@k = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \mathbb{I}(\text{rank}_i \le k)$$
  - `eval_retrieval2.py`: Evaluates retrieval performance specifically on the subset of questions that contain named entities ($n=12$ answerable questions with a high-precision entity).
  - `eval_open.py`: Compares closed candidate search (filtered to the 50 candidate documents) against open-corpus retrieval across all 15,365 indexed chunks.
  - **Key Empirical Finding**: Discovers a negative ablation result: dense BGE retrieval alone achieves $\text{MRR@10} = 0.584$; adding explicit entity boosting drops MRR to $0.561$. Because BGE subword tokenization preserves exact alphanumeric error codes in the dense embedding, adding an explicit lexical boost introduces noise.

---

### 12. `abstain_signal.py`
- **Location**: `techqa-rag/abstain_signal.py`
- **Role in Pipeline**: Retrieval Confidence Proxy Synthesis.
- **Why It Exists**: Tests whether raw retrieval scores can reliably differentiate answerable queries from unanswerable ones.
- **Detailed Mechanics**:
  - Queries ChromaDB for each of the 150 dev sample instances.
  - Extracts the top-5 similarity values $[s_1, s_2, s_3, s_4, s_5]$.
  - Computes two features:
    1. Top-1 absolute similarity: $\text{top1} = s_1$.
    2. Retrieval margin gap: $\text{gap} = s_1 - s_5$.
  - Saves records to `data/abstain_signal.json`.
  - **Key Empirical Finding**: Absolute similarity distributions for answerable and unanswerable queries overlap substantially (top-1 mean $0.841$ vs $0.824$, AUC $0.567$; mean of top-5 $0.801$ vs $0.799$, AUC $0.505$). The candidate lists contain topically relevant documents even for unanswerable questions, rendering absolute similarity uninformative. The margin gap $\text{gap} = s_1 - s_5$ provides better separation (mean $0.062$ vs $0.041$, AUC $0.623$).

---

### 13. `judge.py` & `rejudge50.py`
- **Location**: `techqa-rag/judge.py`, `techqa-rag/rejudge50.py`
- **Role in Pipeline**: Zero-Shot LLM Context Sufficiency Scorer.
- **Why They Exist**: Evaluates whether retrieved passages contain enough information to resolve the user's issue by prompting a local LLM as an impartial judge.
- **Detailed Mechanics**:
  - Context Formatting: Concatenates the top-$k$ ($k=3$) retrieved chunks into a bounded prompt context:
    `[Document Title]\nChunk Content...`
  - Prompt Design:
    ```
    You are assessing whether the provided context contains enough information to answer a technical support question.
    Estimate the probability that the context contains the specific information needed to answer this question.
    0 means the context is definitely missing the needed information.
    100 means the context definitely contains it.
    Reply with a single line, nothing else:
    SUFFICIENCY: <0-100>
    ```
  - Calls local Ollama inference: `ollama.chat(model="llama3.2:3b", options={"temperature": 0})`.
  - Output Parsing: Uses prioritized regex patterns to extract integer confidence scores from model responses:
    `r"SUFFICIENCY\s*:?\s*(\d{1,3})"`, `r"\bas\s+(\d{1,3})\s*%?"`, `r"^\s*(\d{1,3})\s*%?\s*$"`.
    If parsing fails, defaults to $0$ (fail-safe abstention).
  - Emits `data/judge_results.json`.
  - `rejudge50.py`: Diagnostic utility that targets queries assigned default scores of $50$, re-running inference to verify convergence.

---

### 14. `entity_gate.py`
- **Location**: `techqa-rag/entity_gate.py`
- **Role in Pipeline**: Deterministic Safety Interlock & Entity Gate Integration.
- **Why It Exists**: Addresses a known failure mode in small LLMs: when evaluating context sufficiency, models often overestimate relevance on unanswerable questions that share topical vocabulary. `entity_gate.py` implements a deterministic check on required entities.
- **Detailed Mechanics**:
  - Loads judge predictions (`data/judge_results.json`) and dev queries.
  - Identifies critical entities in the query $Q_{\text{high}} \subseteq Q_e$ belonging to `{"ERROR_CODE", "APAR", "CVE", "RETCODE"}`.
  - Gating Condition:
    $$\text{gated} = \begin{cases} \text{True} & \text{if } |Q_{\text{high}}| > 0 \text{ and } \forall e \in Q_{\text{high}}, e \notin \text{Context} \\ \text{False} & \text{otherwise} \end{cases}$$
  - When the gate trips, the model's confidence is capped at 20:
    $$\text{conf\_gated} = \min(\text{conf}, 20)$$
  - Saves output to `data/judge_results_gated.json`.
  - **Key Empirical Finding**: Out of 9 questions where the gate tripped, 8 were confirmed unanswerable ground truths.

---

### 15. `combine.py` & `bootstrap.py`
- **Location**: `techqa-rag/combine.py`, `techqa-rag/bootstrap.py`
- **Role in Pipeline**: Multi-Signal Calibration & Statistical Validation.
- **Why They Exist**: Combines individual heuristic scores (LLM confidence, retrieval gap, top-1 similarity, entity gate) into a calibrated classifier, using cross-validation to prevent data leakage.
- **Detailed Mechanics**:
  - `combine.py`: Evaluates feature combinations using 5-fold Stratified Cross-Validation repeated across 10 random seeds.
  - Builds a standard classification pipeline: `make_pipeline(StandardScaler(), LogisticRegression())`.
  - Generates out-of-fold probability predictions $\hat{p} = P(\text{Answerable} \mid \mathbf{x})$.
  - Evaluates models using ROC-AUC and classification accuracy:
    - LLM judge alone: $\text{AUC} = 0.536 \pm 0.014$
    - Retrieval gap alone: $\text{AUC} = 0.611 \pm 0.007$
    - LLM + Retrieval gap: $\text{AUC} = 0.637 \pm 0.011$
    - Full Ensemble (LLM + Gap + Gate): $\mathbf{\text{AUC} = 0.648 \pm 0.011}$
  - `bootstrap.py`: Executes 2,000 bootstrap iterations over out-of-fold residuals, estimating a 95% Confidence Interval for AUC improvements to verify statistical significance:
    $$\Delta\text{AUC} = +0.044, \quad 95\%\ \text{CI}\ [-0.011, +0.096], \quad P(\text{Gain} > 0) = 0.95$$
    The interval includes zero, so the gain is suggestive but not significant at the 5% level with $n=150$.

---

### 16. `generate.py`
- **Location**: `techqa-rag/generate.py`
- **Role in Pipeline**: Grounded Response Synthesis (Stage 6).
- **Why It Exists**: Generates technical support answers when the system decides not to abstain, constraining the model to retrieved evidence and requiring source citations.
- **Detailed Mechanics**:
  - `build_context(hits, k=3, max_chars_per_chunk=1200)`: Formats context chunks with explicit document headers (`[DOCUMENT ID: swg... | Title: ...]`).
  - Constrained System Prompt:
    Enforces structured formatting and prohibits ungrounded statements:
    - Requires bullet points under clear headings:
      - `### 🔍 Cause & Diagnostic Summary` (Trigger and Root Cause bullets).
      - `### 🛠️ Recommended Resolution Steps` (Numbered action steps with Technote citations).
      - `### 📌 Technote References` (List of cited Technote IDs).
    - Mandates explicit citations (`[DOC_ID]`) for all claims and commands.
    - Prohibits fabrication: requires stating that documentation lacks details if an explicit solution is missing.
  - Temperature Control: Sets `temperature=0.2` in `ollama.chat()` to favor deterministic outputs.

---

### 17. `eval_faithfulness.py`
- **Location**: `techqa-rag/eval_faithfulness.py`
- **Role in Pipeline**: Claim-Level Entailment & Groundedness Audit (Stage 7).
- **Why It Exists**: Evaluates answer quality beyond string overlap (ROUGE/BLEU). Automatically breaks generated answers into atomic factual claims and verifies each claim against the source text.
- **Detailed Mechanics**:
  - `extract_claims(answer)`: Uses `llama3.2:3b` with a specialized prompt to parse generated answers into a JSON list of atomic factual assertions.
  - `verify_claim(claim, context)`: Evaluates each claim against retrieved Technote context via zero-shot natural language inference:
    ```
    Does the DOCUMENTATION CONTEXT directly state or logically entail this specific claim?
    Reply with a single line: VERDICT: <YES or NO>
    ```
  - Calculates Faithfulness:
    $$\text{Faithfulness} = \frac{\text{Supported Claims}}{\text{Total Claims}}$$
  - Compares Abstain-RAG against an "always-answer" baseline. In a pilot run (3 answerable + 3 unanswerable questions), forced answers on unanswerable questions contained 25 claims with 0 supported (faithfulness 0.000); answerable questions averaged 0.556. The sample is too small for firm conclusions.

---

### 18. `eval_validation.py`
- **Location**: `techqa-rag/eval_validation.py`
- **Role in Pipeline**: Master Evaluation Harness & Metrics Exporter.
- **Why It Exists**: Aggregates all project evaluation metrics into a consolidated JSON summary file (`data/evaluation_metrics_summary.json`).
- **Detailed Mechanics**:
  - `compute_retrieval_metrics(questions, search_fn)`: Calculates MRR@10 and Recall@{1,3,5,10}.
  - `compute_abstention_metrics(rows, threshold)`: Computes full confusion matrices (TP, FP, TN, FN), Precision, Recall, F1, and False Answer Rates across threshold sweeps $\tau \in [0, 100]$.
  - Formats ablation tables across dense retrieval, entity-boosted variants, and feature combinations.
  - Writes formatted outputs to `data/evaluation_metrics_summary.json`.

---

### 19. `app.py`
- **Location**: `techqa-rag/app.py`
- **Role in Pipeline**: Full Interactive UI & Demonstration Dashboard.
- **Why It Exists**: Provides an interactive dashboard for querying, exploring retrieved evidence, running live abstention checks, and visualizing evaluation metrics.
- **Detailed Mechanics**:
  - Built with Streamlit (`layout="wide"`) using a custom dark theme.
  - Resource Caching: Uses `@st.cache_resource` to keep models and indexes in memory:
    - `get_search()`: BGE dense search pipeline.
    - `get_judge()`: Zero-shot LLM sufficiency judge.
    - `get_generator()`: Grounded answer generator.
    - `get_extractor()`: Entity regular expression parser.
    - `get_ensemble_model()`: Pre-trained Logistic Regression classifier.
  - **Page 1: Live System**:
    - Supports selecting from dev questions or entering free-form queries.
    - Retrieval sliders: $k \in [3, 10]$, threshold $\tau \in [0, 100]$.
    - Decision Model Selector: Choose between the Full Ensemble (AUC 0.648) or the Standalone LLM Judge (AUC 0.536).
    - Entity Gate Alert: Displays a prominent warning banner when an error code is missing from retrieved context.
    - Metric Dashboard: Displays Ensemble Confidence, Operating Threshold, Retrieval Margin Gap, and Top-1 Similarity.
    - Side-by-Side Dual View: Allows direct comparison of the Naive RAG baseline (forced generation) against Abstain-RAG (safe refusal).
    - Chunk Inspection: Expandable accordions with similarity meters and gold document indicators.
  - **Page 2: Results**:
    - Displays retrieval ablation tables, signal comparisons, interactive confusion matrices, and the Coverage-Accuracy tradeoff curve.
  - **Page 3: Architecture**:
    - Documents the 7-stage pipeline, hardware resource constraints, and academic citations.

---

### 20. `test_setup.py`
- **Location**: `techqa-rag/test_setup.py`
- **Role in Pipeline**: Environment Verification & Smoke Test.
- **Why It Exists**: Verifies that dependencies and models are functional before starting multi-stage pipeline runs.
- **Detailed Mechanics**:
  - Tests local Ollama execution by requesting an echo response from `llama3.2:3b`.
  - Verifies embedding generation using `BAAI/bge-small-en-v1.5`.
  - Creates an in-memory ChromaDB collection to verify vector indexing operations.
  - Runs spaCy NER over sample error code text to verify pattern matching.

---

## Complete Data Artifact Directory Reference

The `data/` directory contains all corpus extractions, metadata mappings, and evaluation outputs:

| File Name | Size / Records | Description & Pipeline Utility |
|---|---|---|
| `training_dev_technotes.json` | 278 MB | Raw IBM Technote corpus containing documentation for train and dev splits. |
| `dev_Q_A.json` | 310 QA pairs | Full released development split containing questions, ground truths, and candidate lists. |
| `dev_sample.json` | 150 QA pairs | Balanced dev sample (75 answerable / 75 unanswerable) used for development and tuning. |
| `dev_corpus.json` | 66 MB / 6,498 docs | Subset of Technotes referenced across the 150 dev sample instances. |
| `chunks.json` | 53 MB / 15,365 chunks | Chunked corpus segments (~2,000 chars, 400 overlap) with prepended document titles. |
| `chroma/` | SQLite + HNSW index | ChromaDB persistent store holding 384-dimensional BGE embeddings and metadata. |
| `df.json` | 173 KB | Term document frequency table used for calculating IDF boosts. |
| `entity_df.json` | 194 KB | Frequency distribution table mapping entities to their occurrence counts. |
| `abstain_signal.json` | 19 KB | Retrieval confidence proxy metrics (top-1 similarity and margin gap) for dev instances. |
| `judge_results.json` | 23 KB | Raw context sufficiency scores output by the LLM judge. |
| `judge_results_gated.json` | 31 KB | Combined evaluation dataset containing judge scores, gap metrics, and entity gate flags. |
| `evaluation_metrics_summary.json` | 4.8 KB | Consolidated evaluation metrics covering retrieval, classification, and faithfulness. |
| `validation_reference.json` | 20 QA pairs | Released validation set with ground truth annotations. |
| `validation_technotes.json` | 10 MB | Technotes associated with the 20 validation questions. |

---

## Machine Learning & Statistical Formulation

### 1. Vector Space Retrieval Model
Passages $d \in \mathcal{D}$ and queries $q \in \mathcal{Q}$ are mapped to 384-dimensional embeddings:
$$\mathbf{v}_d = f_{\text{enc}}(\text{title}_d \circ d), \quad \mathbf{v}_q = f_{\text{enc}}(\text{prefix} \circ q)$$
Candidate similarity is measured using cosine similarity:
$$\text{Sim}(q, d) = \mathbf{v}_q^\top \mathbf{v}_d \in [-1, 1]$$

### 2. Retrieval Score Margin
Given sorted candidate similarities $s_{(1)} \ge s_{(2)} \ge \dots \ge s_{(k)}$:
$$\text{gap}(q) = s_{(1)} - s_{(k)}$$
A larger margin indicates that the top candidate is distinct from the background distribution.

### 3. Entity Hard Gating Function
Let $Q_e = \text{Extract}(q)$ and $C_e = \bigcup_{i=1}^k \text{Extract}(d_i)$. For high-precision entity categories $\mathcal{H} = \{\text{ERROR\_CODE}, \text{APAR}, \text{CVE}, \text{RETCODE}\}$:
$$\text{High}(Q) = \{e \in Q_e \mid \text{Category}(e) \in \mathcal{H}\}$$
The hard gate indicator $g(q) \in \{0, 1\}$ is defined as:
$$g(q) = \mathbb{I}\left(|\text{High}(Q)| > 0 \;\land\; \text{High}(Q) \cap C_e = \emptyset\right)$$

### 4. Calibrated Multi-Signal Logistic Regression
Given feature vector $\mathbf{x} = [\text{conf}_{\text{LLM}}, \, \text{gap}, \, g(q)]^\top$ (adding $s_{(1)}$ lowers CV AUC from 0.648 to 0.639, so it is excluded):
$$z = \mathbf{w}^\top \left(\frac{\mathbf{x} - \boldsymbol{\mu}}{\boldsymbol{\sigma}}\right) + b$$
$$P(\text{Answerable} \mid \mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-z}}$$
Final classification applies operating threshold $\tau$ and safety gating:
$$\hat{Y} = \begin{cases} \text{ABSTAIN} & \text{if } g(q) = 1 \text{ or } P(\text{Answerable} \mid \mathbf{x}) < \tau \\ \text{ANSWER} & \text{otherwise} \end{cases}$$

---

## Academic Alignment with NLP Course Syllabi

| Course Syllabus Unit | Topic & Theoretical Concept | Concrete Implementation in Abstain-RAG |
|---|---|---|
| **Unit 2** | Text Representation & Lexical Vectorization | Term Document Frequency (`df.json`), token-level Inverse Document Frequency ($\text{IDF}$), lexical entity overlap diagnostics (`check_qmatch.py`). |
| **Unit 4** | Syntactic Analysis & Named Entity Recognition | Regular-expression `EntityRuler` (`entity_ruler.py`), boundary resolution algorithms (`entity_stats.py`), entity hard gating (`entity_gate.py`). |
| **Unit 5** | Vector Space Models & Dense Semantic Search | Sentence-transformers, BGE dense embeddings, cosine space geometry, persistent HNSW vector indexing (`build_index.py`, `retrieve.py`). |
| **Unit 7** | Applied Information Retrieval & Question Answering | Retrieval-Augmented Generation, zero-shot context evaluation (`judge.py`), claim-level faithfulness audits (`eval_faithfulness.py`). |

---

## Setup & Execution Guide

### Environment Preparation
```bash
# Clone and enter repository
cd nlp-proj/techqa-rag

# Activate virtual environment
source venv/bin/activate

# Verify local dependencies
python test_setup.py
```

### Running Pipeline Scripts
```bash
# 1. Evaluate Information Retrieval (Dense vs Entity Boosted)
python eval_retrieval.py

# 2. Re-compute Multi-Signal Logistic Regression Cross-Validation
python combine.py

# 3. Run Statistical Bootstrap Significance Test
python bootstrap.py

# 4. Run Claim-Level Faithfulness & Groundedness Audit
python eval_faithfulness.py

# 5. Export Master Metrics Summary
python eval_validation.py
```

### Launching the Interactive Dashboard
```bash
streamlit run app.py
```
Access the application locally at `http://localhost:8501`.
