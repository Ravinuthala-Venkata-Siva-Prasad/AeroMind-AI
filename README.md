# AeroMind AI

**Predictive Aircraft Maintenance Intelligence Platform**

AeroMind AI is a research project combining **Remaining Useful Life
(RUL) prediction** and **Retrieval-Augmented Generation (RAG)** to
explore engine degradation data and historical aircraft maintenance
records.

It provides two main capabilities:

-   **RUL prediction:** an LSTM model estimates Remaining Useful Life
    from NASA C-MAPSS FD001 sensor sequences.
-   **Maintenance-record question answering:** hybrid retrieval searches
    MaintNet records and a Groq-hosted LLM generates answers with source
    record references.

> **Scope:** This is an educational and research prototype. It is not
> approved for aircraft maintenance, airworthiness or return-to-service
> decisions.

## Project Features

-   LSTM-based RUL prediction using 30-cycle input sequences.
-   FAISS dense retrieval and BM25 lexical retrieval.
-   Reciprocal Rank Fusion (RRF).
-   CrossEncoder reranking.
-   Groq-hosted LLM answer generation.
-   FastAPI backend and HTML/CSS/JavaScript frontend.
-   Regression, retrieval and human answer-quality evaluation.

## Technology Stack

  Area                  Technology
  --------------------- ------------------------
  Language              Python
  Deep learning         PyTorch, LSTM
  Predictive dataset    NASA C-MAPSS FD001
  Maintenance records   MaintNet
  Dense retrieval       FAISS
  Lexical retrieval     BM25
  Rank fusion           Reciprocal Rank Fusion
  Reranking             CrossEncoder
  LLM                   Groq
  Backend               FastAPI
  Frontend              HTML, CSS, JavaScript
  Environment           uv

## Architecture

``` mermaid
flowchart TD
    A[NASA C-MAPSS FD001] --> B[Preprocessing]
    B --> C[30-cycle sequences]
    C --> D[LSTM model]
    D --> E[RUL prediction]

    F[MaintNet records] --> G[Text preprocessing]
    G --> H[FAISS + BM25]
    H --> I[Reciprocal Rank Fusion]
    I --> J[CrossEncoder reranking]
    J --> K[Retrieved records]
    K --> L[Groq LLM]
    L --> M[Answer with source references]

    E --> N[FastAPI]
    M --> N
    N --> O[HTML frontend]
```

# Evaluation Results

The following tables show the measured results from the current project
evaluation. RUL prediction, RAG retrieval and human answer review are
separate evaluations; their scores should not be combined into one
model-accuracy figure.

## 1. RUL Prediction Results --- NASA C-MAPSS FD001

**Evaluation set:** 100 test engines\
**Model:** LSTM\
**Input sequence length:** 30 cycles

  ------------------------------------------------------------------------
  Metric                                       Score Meaning
  --------------------- ---------------------------- ---------------------
  MAE                             **17.6482 cycles** Average absolute
                                                     difference between
                                                     predicted and actual
                                                     RUL

  RMSE                            **25.7810 cycles** Error metric that
                                                     penalizes larger
                                                     prediction errors
                                                     more heavily

  R² Score                                **0.6151** Proportion of target
                                                     variance explained by
                                                     the model
  ------------------------------------------------------------------------

**Interpretation:** The model's average absolute error was approximately
17.65 cycles. The R² score indicates that the model explains
approximately 61.51% of the variance in this test set. These are
dataset-specific results, not real-aircraft reliability estimates.

## 2. RAG Retrieval Results --- MaintNet

**Evaluation set:** 3 labelled questions\
**Retrieval depth:** Top 5 records (`K = 5`)\
**Retrieval pipeline:** FAISS + BM25 + RRF + CrossEncoder

### Overall retrieval scores

  ------------------------------------------------------------------------
  Metric                                       Score Meaning
  --------------------- ---------------------------- ---------------------
  Precision@5                             **46.67%** Percentage of the top
                                                     5 retrieved records
                                                     that are relevant,
                                                     averaged across
                                                     questions

  Recall@5                                **73.33%** Percentage of all
                                                     labelled relevant
                                                     records retrieved in
                                                     the top 5, averaged
                                                     across questions

  MRR                                     **1.0000** Mean Reciprocal Rank;
                                                     first relevant result
                                                     was ranked first for
                                                     every question

  HitRate@5                                 **100%** Percentage of
                                                     questions with at
                                                     least one relevant
                                                     result in the top 5
  ------------------------------------------------------------------------

### Retrieval results for each question

  ---------------------------------------------------------------------------------
  Query                 Relevant   Precision@5     Recall@5   Reciprocal Hit@5
                         records                                    Rank 
                       retrieved                                         
  ----------------- ------------ ------------- ------------ ------------ ----------
  Engine oil leaks        5 of 5      **100%**      **20%**       1.0000 Yes

  Engine                  1 of 5       **20%**     **100%**       1.0000 Yes
  overtemperature                                                        

  Spark plug              1 of 5       **20%**     **100%**       1.0000 Yes
  fouling                                                                

  **Average**                ---    **46.67%**   **73.33%**   **1.0000** **100%**
  ---------------------------------------------------------------------------------

**How to read the table:** Precision measures how many retrieved records
are relevant. Recall measures how many of the known relevant records
were found. For the oil-leak question, 5 of 25 labelled relevant records
were retrieved, giving 20% recall. For the other two questions, all
labelled relevant records were retrieved in the top five.

**Interpretation:** Every query returned at least one relevant record,
and its first relevant result ranked first. Precision varies across
questions, so there is room to reduce irrelevant retrieved records.

**Limitation:** This benchmark contains only three labelled questions.
The results are preliminary and depend on the quality and completeness
of the manually assigned relevance labels. A larger test set is needed
before making broad performance claims.

## 3. Generated Answer Quality --- Human Review

Three generated answers were checked against the original MaintNet
records. Each dimension was scored from 1 (poor) to 5 (excellent).

### Human review scores by question

  -----------------------------------------------------------------------------
  Question                 Factual       Citation  Relevance / 5 Completeness /
                     grounding / 5    support / 5                             5
  ----------------- -------------- -------------- -------------- --------------
  Engine oil leaks               5              5              5              3

  Engine                         5              5              5              5
  overtemperature                                                

  Spark plug                     5              5              5              4
  fouling                                                        

  **Average**             **5.00**       **5.00**       **5.00**       **4.00**
  -----------------------------------------------------------------------------

### Overall human-review score

  Measure                                        Result
  -------------------------------------- --------------
  Total questions reviewed                        **3**
  Total dimensions scored                         **4**
  Average across all dimension scores      **4.75 / 5**
  Percentage of maximum possible score          **95%**

**Scoring note:** 4.75/5 is the arithmetic average of reviewer-assigned
scores across four dimensions and three answers. It is not automated
answer accuracy, model confidence or a statistically validated quality
estimate. The sample is small and should be expanded with additional
questions and independent reviewers.

## 4. Citation Integrity

  ---------------------------------------------------------------------------
  Check                                                                Result
  ---------------------------------- ----------------------------------------
  Example API responses with                                       **3 of 3**
  `citation_integrity_pass = true`   

  Example response                                                   **100%**
  citation-integrity status          
  ---------------------------------------------------------------------------

This reflects the returned citation-integrity field for the three
example API responses. It does not prove that every answer statement is
semantically supported; source-level answer review is a separate check.

## 5. Evaluation Summary

  -------------------------------------------------------------------------
  Evaluation area     Dataset / sample Metric                        Result
                                  size                 
  --------------- -------------------- --------------- --------------------
  RUL prediction      100 test engines MAE               **17.6482 cycles**

  RUL prediction      100 test engines RMSE              **25.7810 cycles**

  RUL prediction      100 test engines R² Score                  **0.6151**

  RAG retrieval            3 questions Precision@5               **46.67%**

  RAG retrieval            3 questions Recall@5                  **73.33%**

  RAG retrieval            3 questions MRR                       **1.0000**

  RAG retrieval            3 questions HitRate@5                   **100%**

  Human answer               3 answers Average review          **4.75 / 5**
  review                               score           

  Citation         3 example responses Returned pass              **3 / 3**
  integrity                            status          
  -------------------------------------------------------------------------

**Important:** These are separate metrics for separate tasks. Do not
interpret the 95% human-review score or 100% retrieval hit rate as
overall AeroMind AI accuracy. The RAG and human-review samples are small
preliminary evaluations.

## How It Works

### RUL prediction

1.  Load NASA C-MAPSS FD001 sensor data.
2.  Preprocess sensor measurements.
3.  Create 30-cycle sequences.
4.  Pass sequences to the LSTM regression model.
5.  Evaluate predicted RUL against the provided test-set labels.

### Maintenance-record question answering

1.  User submits a maintenance-related question.
2.  FAISS performs semantic retrieval.
3.  BM25 performs lexical retrieval.
4.  RRF combines the rankings.
5.  CrossEncoder reranks candidate records.
6.  The selected records are passed to the Groq-hosted LLM.
7.  The API returns an answer and source record references.

## Getting Started

### Requirements

-   Python version supported by the project dependencies.
-   `uv` installed.
-   Access to the required datasets.
-   Groq API key for LLM-based question answering.

### Installation

``` powershell
git clone https://github.com/Ravinuthala-Venkata-Siva-Prasad/AeroMind-AI.git
cd AeroMind-AI
uv sync
```

Set your API key in the current PowerShell session. Do not commit API
keys:

``` powershell
$env:GROQ_API_KEY = "YOUR_GROQ_API_KEY"
```

Start the FastAPI application using the entry point configured in the
repository.

When the application is running:

  Resource            Local URL
  ------------------- ------------------------------------
  Web application     `http://127.0.0.1:8000/app/`
  API documentation   `http://127.0.0.1:8000/api/docs`
  Health check        `http://127.0.0.1:8000/api/health`

## Reproduce the Evaluation

Start the API, then run:

``` powershell
uv run python reports/evaluate_aeromind.py `
    --base-url "http://127.0.0.1:8000" `
    --rul-ground-truth "data/raw/CMAPSSData/RUL_FD001.txt" `
    --rag-dataset "data/evaluation/rag_dataset.csv" `
    --top-k 5 `
    --timeout 120 `
    --output "reports/evaluation/aeromind_metrics.json"
```

The RAG evaluation CSV must contain:

``` csv
question,relevant_record_ids
```

### Evaluation artefacts

  ----------------------------------------------------------------------------------------------------------------------
  File                                                                               Purpose
  ---------------------------------------------------------------------------------- -----------------------------------
  `reports/evaluate_aeromind.py`                                                     Evaluation script

  `reports/evaluation/aeromind_metrics.json`                                         Combined evaluation output

  `data/evaluation/rag_dataset.csv`                                                  Questions and relevant record IDs

  `data/evaluation/end_to_end_hybrid_rag/human_answer_quality_review_template.csv`   Human review by question

  `data/evaluation/end_to_end_hybrid_rag/human_evaluation_summary.csv`               Average human-review scores

  `data/evaluation/end_to_end_hybrid_rag/citation_integrity_summary.csv`             Citation-integrity summary
  ----------------------------------------------------------------------------------------------------------------------

## Datasets

-   **NASA C-MAPSS FD001:** used for RUL prediction.
-   **MaintNet:** used for historical maintenance-record retrieval and
    answer generation.

Check dataset licences and redistribution terms before publishing
dataset files in this repository.

## Limitations and Future Work

-   Expand the RAG benchmark beyond three questions.
-   Independently review and version the relevance labels.
-   Compare FAISS-only, BM25-only, hybrid retrieval and reranking.
-   Add multiple human reviewers and a documented scoring rubric.
-   Fix generated-answer text encoding issues.
-   Evaluate claim-level support for every cited answer statement.
-   Compare the RUL model against baseline models and evaluate
    additional C-MAPSS subsets.

## Scope and Safety

AeroMind AI is an educational and research prototype. It is not
certified or approved for aviation maintenance decisions. Model
predictions and generated summaries may be incomplete or incorrect. Real
aircraft maintenance must rely on approved maintenance documentation and
appropriately authorized aviation professionals.

## Author

**Ravinuthala Venkata Siva Prasad**

-   GitHub:
    [Profile](https://github.com/Ravinuthala-Venkata-Siva-Prasad)
-   Repository:
    [AeroMind-AI](https://github.com/Ravinuthala-Venkata-Siva-Prasad/AeroMind-AI)
-   LinkedIn:
    [Profile](https://www.linkedin.com/in/ravinuthala-venkata-siva-prasad/)

------------------------------------------------------------------------
