# AeroMind AI

### Predictive Aircraft Maintenance Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-ee4c2c)](https://pytorch.org/)
[![RAG](https://img.shields.io/badge/AI-Hybrid%20RAG-purple)](#retrieval-augmented-generation-rag)
[![Status](https://img.shields.io/badge/Project-Research%20%2F%20Demo-orange)](#important-safety-and-scope)

AeroMind AI is an end-to-end research and demonstration platform that
combines **Remaining Useful Life (RUL) prediction** with
**retrieval-augmented generation (RAG)** to explore aircraft-engine
predictive maintenance data and historical maintenance records.

The project brings together two complementary capabilities:

1.  **Predictive analytics:** estimates the remaining useful life of an
    engine using a sequence-based deep-learning model trained on NASA
    C-MAPSS FD001 data.
2.  **Maintenance-record intelligence:** retrieves relevant historical
    MaintNet records and uses a language model to produce a grounded,
    source-linked summary.

> **Important:** AeroMind AI is an educational/research prototype. It is
> not an approved aircraft maintenance system, does not provide
> maintenance instructions or airworthiness decisions, and must not be
> used to operate, inspect, repair, or return an aircraft to service.

------------------------------------------------------------------------

## At a glance

  ----------------------------------------------------------------------------
  Area                                Implementation
  ----------------------------------- ----------------------------------------
  Predictive-maintenance dataset      NASA C-MAPSS FD001

  Prediction target                   Remaining Useful Life (RUL), in cycles

  Predictive model                    LSTM

  Maintenance-record dataset          MaintNet

  Retrieval                           FAISS dense retrieval + BM25 lexical
                                      retrieval

  Result fusion                       Reciprocal Rank Fusion (RRF)

  Reranking                           `cross-encoder/ms-marco-MiniLM-L-6-v2`

  LLM provider                        Groq

  API                                 FastAPI

  User interface                      HTML, CSS and JavaScript

  Development environment             Python with `uv`

  Evaluation                          Regression metrics, retrieval metrics,
                                      human answer review and
                                      citation-integrity checks
  ----------------------------------------------------------------------------

## Why this project?

Aircraft maintenance information is spread across sensor measurements
and historical maintenance records. These data sources support different
analytical tasks:

-   Sensor time-series data can be used to estimate how many operating
    cycles remain before an engine reaches the defined end-of-life
    condition in the dataset.
-   Historical maintenance records can help a user find similar
    previously recorded issues and review the actions documented in
    those records.

AeroMind AI demonstrates how predictive modelling and evidence-oriented
retrieval can be combined in one application. It does **not** claim that
a historical record is a diagnosis or that an RUL estimate predicts the
failure time of a real aircraft engine.

## System architecture

``` mermaid
flowchart TD
    A[NASA C-MAPSS FD001] --> B[Preprocessing and sequence creation]
    B --> C[LSTM RUL model]
    C --> D[RUL prediction and regression evaluation]

    E[MaintNet maintenance records] --> F[Text preprocessing]
    F --> G[Document representation and indexing]
    G --> H1[FAISS dense retrieval]
    G --> H2[BM25 lexical retrieval]
    H1 --> I[Reciprocal Rank Fusion]
    H2 --> I
    I --> J[Cross-Encoder reranking]
    J --> K[Selected source records]
    K --> L[Groq-hosted LLM]
    L --> M[Grounded answer with record references]

    D --> N[FastAPI application]
    M --> N
    N --> O[HTML / CSS / JavaScript interface]
```

## Main capabilities

### 1. Remaining Useful Life prediction

-   Uses NASA C-MAPSS FD001 engine run-to-failure data.
-   Builds fixed-length time-series input sequences (30 cycles).
-   Trains an LSTM-based regression model to estimate RUL.
-   Evaluates predictions against the supplied FD001 test-set RUL
    labels.

**Reported test-set results**

  ------------------------------------------------------------------------
  Metric                                      Result How to interpret it
  --------------------- ---------------------------- ---------------------
  MAE                               **17.65 cycles** Mean absolute
                                                     prediction error was
                                                     about 17.65 cycles.

  RMSE                              **25.78 cycles** Penalizes larger
                                                     prediction errors
                                                     more strongly than
                                                     MAE.

  R²                                      **0.6151** The model explains
                                                     approximately 61.5%
                                                     of the target
                                                     variance on this
                                                     evaluation set.
  ------------------------------------------------------------------------

These results are from the current FD001 evaluation run (100 test
engines). They are dataset-specific experimental results, not a
real-world aircraft reliability guarantee. They should be reproduced
using the same preprocessing, model checkpoint and evaluation procedure
before being used in a formal comparison.

### 2. Retrieval-Augmented Generation (RAG)

The maintenance-record question-answering workflow uses a hybrid
retrieval pipeline:

1.  **FAISS** retrieves semantically similar records using vector
    similarity.
2.  **BM25** retrieves records based on lexical term matching.
3.  **Reciprocal Rank Fusion (RRF)** combines the ranked results.
4.  A **CrossEncoder reranker** reorders candidate records for query
    relevance.
5.  The selected records are supplied to a **Groq-hosted language
    model**.
6.  The API returns an answer with source record IDs and a
    citation-integrity status.

The purpose of hybrid retrieval is to combine semantic matching with
exact maintenance terminology and identifiers. The language model is
instructed to answer from the retrieved evidence and to disclose the
limits of the retrieved set.

### 3. API and web application

-   FastAPI exposes the application endpoints.
-   The RAG query endpoint used during evaluation is
    `POST /api/rag/query`.
-   Health endpoint: `/api/health`.
-   Interactive API documentation: `/api/docs`.
-   The web interface uses HTML, CSS and JavaScript rather than
    Streamlit.

Local development URLs (when the API is running):

  Resource            URL
  ------------------- ------------------------------------
  Web application     `http://127.0.0.1:8000/app/`
  API documentation   `http://127.0.0.1:8000/api/docs`
  Health check        `http://127.0.0.1:8000/api/health`

------------------------------------------------------------------------

## Evaluation methodology

AeroMind AI is evaluated at multiple levels. This is important because a
plausible generated answer alone does not prove that retrieval is good,
that the answer is supported, or that the predictive model generalizes.

### A. RUL regression evaluation

The model is compared with the ground-truth RUL values supplied for NASA
C-MAPSS FD001.

-   **MAE:** average absolute difference between predicted and true RUL.
-   **RMSE:** square root of the average squared prediction error;
    larger errors have greater influence.
-   **R²:** proportion of target variance explained by the model
    relative to a mean-prediction baseline.

Current results:

  Metric     Current result
  -------- ----------------
  MAE        17.6482 cycles
  RMSE       25.7810 cycles
  R²                 0.6151

### B. Retrieval evaluation

The current API retrieval benchmark contains **3 labelled questions**,
with a top-k value of 5. Relevant record IDs were manually labelled and
checked against the MaintNet source records.

  ------------------------------------------------------------------------
  Metric                                      Result Meaning
  --------------------- ---------------------------- ---------------------
  Precision@5                             **46.67%** Average fraction of
                                                     the five retrieved
                                                     records that were
                                                     labelled relevant.

  Recall@5                                **73.33%** Average fraction of
                                                     labelled relevant
                                                     records retrieved in
                                                     the top five.

  MRR                                     **1.0000** The first relevant
                                                     result was ranked
                                                     first for each test
                                                     question.

  HitRate@5                                 **100%** At least one relevant
                                                     record appeared in
                                                     the top five for
                                                     every test question.
  ------------------------------------------------------------------------

**Interpretation:** The current test queries all returned at least one
relevant record, and the first relevant result was ranked first.
However, precision and recall show that irrelevant records were also
retrieved and that not all labelled relevant records appeared in the top
five.

**Evaluation limitation:** Three questions are a very small benchmark.
These figures are preliminary and should not be treated as evidence of
broad retrieval performance. Expand the benchmark with more
representative questions, independently reviewed relevance labels, and
additional edge cases before making comparative performance claims.

### C. Human review of generated answers

Three generated answers were checked against the original MaintNet
records:

-   Engine oil leaks
-   Engine overtemperature
-   Spark plug fouling

Reviewers scored each answer from 1 to 5 on factual grounding, citation
support, relevance and completeness.

  Human-review dimension                          Average score
  --------------------------------------------- ---------------
  Factual grounding                                **5.00 / 5**
  Citation support                                 **5.00 / 5**
  Relevance                                        **5.00 / 5**
  Completeness                                     **4.00 / 5**
  **Overall mean across the four dimensions**      **4.75 / 5**

The overall mean is the average of the four dimension averages. It is a
small-sample, reviewer-assigned score---not an automated accuracy score
or a statistically validated quality estimate.

The review notes also recorded text-encoding/mojibake issues in
generated answer output. This is a presentation-quality issue that
should be fixed and retested.

### D. Citation-integrity checks

The API returns a `citation_integrity_pass` field. This check concerns
citation/source-reference integrity; it does not establish that a
generated statement is semantically correct. Semantic support was
separately reviewed against the original records for the three sample
questions.

The project includes a citation-integrity summary file. Report an
aggregate pass rate only after checking the actual contents of that
summary; do not infer it from a single successful response.

------------------------------------------------------------------------

## Reproduce the evaluation

Run the API locally before running the evaluation script. The following
command uses the project evaluation script and the current test data:

``` powershell
uv run python reports/evaluate_aeromind.py `
    --base-url "http://127.0.0.1:8000" `
    --rul-ground-truth "data/raw/CMAPSSData/RUL_FD001.txt" `
    --rag-dataset "data/evaluation/rag_dataset.csv" `
    --top-k 5 `
    --timeout 120 `
    --output "reports/evaluation/aeromind_metrics.json"
```

The RAG evaluation CSV is expected to contain:

``` csv
question,relevant_record_ids
```

`relevant_record_ids` should contain the manually reviewed relevant
record IDs in the format expected by the evaluation script. Keep the
relevance labels version-controlled and document any changes to them,
because changing gold labels changes Precision@K and Recall@K.

Human-review artefacts are stored in:

``` text
data/evaluation/end_to_end_hybrid_rag/
├── citation_integrity_summary.csv
├── human_answer_quality_review_template.csv
└── human_evaluation_summary.csv
```

The combined evaluation output is written to:

``` text
reports/evaluation/aeromind_metrics.json
```

------------------------------------------------------------------------

## Data sources

### NASA C-MAPSS

The RUL model uses the FD001 subset of NASA's Commercial Modular
Aero-Propulsion System Simulation (C-MAPSS) dataset. The project uses
the training data, test data and provided test-set RUL labels.

Expected local files:

``` text
data/raw/CMAPSSData/
├── train_FD001.txt
├── test_FD001.txt
└── RUL_FD001.txt
```

Use the original dataset documentation and terms when describing the
benchmark. The simulated engine data should not be presented as live
aircraft telemetry.

### MaintNet

The RAG component uses a processed MaintNet maintenance-record dataset:

``` text
data/processed/maintenance_nlp/maintnet_nlp_processed.csv
```

The processed file used in the current evaluation contains 6,169 records
and includes record identifiers, problem descriptions, action
descriptions and processed text fields.

Check the dataset's licence, terms of use, attribution requirements and
redistribution permissions before publishing or committing the dataset.
Do not upload data that you are not permitted to redistribute.

------------------------------------------------------------------------

## Technology stack

  -----------------------------------------------------------------------
  Category                            Tools
  ----------------------------------- -----------------------------------
  Language                            Python

  Deep learning                       PyTorch, LSTM

  Predictive-maintenance data         NASA C-MAPSS FD001

  Maintenance records                 MaintNet

  Dense retrieval                     FAISS

  Lexical retrieval                   BM25

  Ranking fusion                      Reciprocal Rank Fusion

  Reranking                           Sentence Transformers CrossEncoder

  LLM                                 Groq API

  Backend                             FastAPI

  Frontend                            HTML, CSS, JavaScript

  Environment and dependencies        `uv`

  Evaluation                          MAE, RMSE, R², Precision@K,
                                      Recall@K, MRR, HitRate@K and human
                                      review
  -----------------------------------------------------------------------

## Run locally

### Prerequisites

-   Python version compatible with the project's pinned dependencies.
-   `uv` installed.
-   Access to the project datasets.
-   A Groq API key for LLM-backed RAG responses.

### Setup

``` powershell
git clone https://github.com/Ravinuthala-Venkata-Siva-Prasad/AeroMind-AI.git
cd AeroMind-AI

uv sync
```

Set your Groq API key in the current PowerShell session (do not commit
the key):

``` powershell
$env:GROQ_API_KEY = "YOUR_GROQ_API_KEY"
```

Start the API using the project's configured FastAPI/Uvicorn entry
point. The exact module path depends on the current repository
entry-point configuration. Once started, check:

``` text
http://127.0.0.1:8000/api/health
http://127.0.0.1:8000/api/docs
```

If the repository uses a different environment variable name or startup
command, follow the current `.env.example`, project configuration and
application entry point.

------------------------------------------------------------------------

## Repository evaluation artefacts

The evaluation files make the reported results auditable:

  ----------------------------------------------------------------------------------------------------------------------
  File                                                                               Purpose
  ---------------------------------------------------------------------------------- -----------------------------------
  `reports/evaluation/aeromind_metrics.json`                                         Combined RUL and RAG evaluation
                                                                                     output

  `data/evaluation/rag_dataset.csv`                                                  RAG evaluation questions and
                                                                                     relevance labels

  `data/evaluation/hybrid_rag/hybrid_rag_test_set.csv`                               Hybrid retrieval test questions and
                                                                                     relevant IDs

  `data/evaluation/end_to_end_hybrid_rag/human_answer_quality_review_template.csv`   Per-question human answer review

  `data/evaluation/end_to_end_hybrid_rag/human_evaluation_summary.csv`               Average human-review scores

  `data/evaluation/end_to_end_hybrid_rag/citation_integrity_summary.csv`             Citation-integrity summary

  `data/processed/end_to_end_hybrid_rag/`                                            Saved example RAG responses
  ----------------------------------------------------------------------------------------------------------------------

These artefacts should be included in the repository only when they do
not expose secrets, restricted datasets, personal information or other
sensitive content.

## Current limitations and next improvements

The current results are a baseline, not a final production validation.
The most useful next steps are:

1.  **Expand the RAG benchmark:** increase the number and variety of
    labelled questions, including paraphrases, ambiguous queries,
    no-answer cases and multi-record questions.
2.  **Strengthen relevance labels:** independently review relevant
    record IDs and preserve a versioned gold dataset.
3.  **Improve answer evaluation:** use multiple human reviewers, a
    documented scoring rubric and adjudication for disagreements.
4.  **Fix text encoding:** remove mojibake in generated answers and
    verify punctuation, symbols and units from source records.
5.  **Measure citation support:** assess each material answer claim
    against its cited source, not just whether a record ID exists.
6.  **Benchmark retrieval variants:** compare FAISS-only, BM25-only,
    hybrid RRF and hybrid-plus-reranking on the same held-out queries.
7.  **Validate RUL generalization:** document preprocessing and split
    strategy, compare against simple baselines, and report results
    across additional C-MAPSS subsets where appropriate.
8.  **Improve operational safeguards:** keep the research-only
    disclaimer visible and prevent generated text from being mistaken
    for approved maintenance data.

## Important safety and scope

AeroMind AI is a research and educational demonstration. Its predictions
and generated summaries are not certified, validated or approved for
aviation maintenance decisions. Historical records may be incomplete,
ambiguous or incorrectly retrieved; model outputs may be wrong. Always
use approved aircraft maintenance documentation and appropriately
authorized aviation professionals for real maintenance work.

## Author

**Ravinuthala Venkata Siva Prasad**

-   GitHub:
    [Ravinuthala-Venkata-Siva-Prasad](https://github.com/Ravinuthala-Venkata-Siva-Prasad)
-   Project repository:
    [AeroMind-AI](https://github.com/Ravinuthala-Venkata-Siva-Prasad/AeroMind-AI)
-   LinkedIn:
    [Profile](https://www.linkedin.com/in/ravinuthala-venkata-siva-prasad/)

------------------------------------------------------------------------

*This README reports the current project configuration and evaluation
run. Re-run the evaluation after changing data, labels, preprocessing,
model weights, retrieval settings or prompts, and update the reported
results accordingly.*
