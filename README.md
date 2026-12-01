# AeroMind AI

**Predictive Aircraft Maintenance Intelligence Platform**

AeroMind AI is a research project that combines **Remaining Useful Life (RUL) prediction** with **Retrieval-Augmented Generation (RAG)** to analyse engine degradation data and search historical aircraft maintenance records.

- **RUL prediction:** An LSTM model estimates Remaining Useful Life from NASA C-MAPSS FD001 sensor sequences.
- **Maintenance-record question answering:** A hybrid retrieval pipeline searches MaintNet records and uses a Groq-hosted LLM to generate answers with source record references.

> **Scope:** This is an educational and research prototype. It is not approved for aircraft maintenance, airworthiness or return-to-service decisions.

## Features

- LSTM-based RUL prediction using 30-cycle input sequences.
- FAISS dense retrieval and BM25 lexical retrieval.
- Reciprocal Rank Fusion (RRF).
- CrossEncoder reranking.
- Groq-hosted LLM answer generation.
- FastAPI backend and HTML, CSS and JavaScript frontend.
- Regression, retrieval and human answer-quality evaluation.

## Technology Stack

| Area | Technology |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch, LSTM |
| Predictive dataset | NASA C-MAPSS FD001 |
| Maintenance records | MaintNet |
| Dense retrieval | FAISS |
| Lexical retrieval | BM25 |
| Rank fusion | Reciprocal Rank Fusion |
| Reranking | CrossEncoder |
| LLM | Groq |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Environment | uv |
| Containerization | Docker |
| Continuous Integration | GitHub Actions |
| Cloud infrastructure | AWS EC2, AWS Systems Manager (SSM) |
| Workload identity | AWS IAM OIDC provider, GitHub Actions OIDC |

## Architecture

```mermaid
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

The following tables show the measured results from the current project evaluation. RUL prediction, RAG retrieval and human answer review are different evaluations. Their scores should not be combined into one model-accuracy figure.

## 1. RUL Prediction — NASA C-MAPSS FD001

**Evaluation set:** 100 test engines  
**Model:** LSTM  
**Input sequence length:** 30 cycles

| Metric | Score | Unit |
|---|---:|---|
| MAE | **17.6482** | Cycles |
| RMSE | **25.7810** | Cycles |
| R² Score | **0.6151** | R² |

- **MAE:** average absolute difference between predicted and actual RUL.
- **RMSE:** error metric that penalises larger prediction errors more heavily.
- **R²:** proportion of target variance explained by the model.

**Interpretation:** The average absolute prediction error on this test set was approximately 17.65 cycles. The R² score indicates that the model explains approximately 61.51% of the variance in the evaluated targets. These are dataset-specific results, not real-aircraft reliability estimates.

## 2. RAG Retrieval — MaintNet

**Evaluation set:** 3 labelled questions  
**Retrieval depth:** Top 5 records (`K = 5`)  
**Pipeline:** FAISS + BM25 + RRF + CrossEncoder

### Overall retrieval metrics

| Metric | Score | Percentage | Meaning |
|---|---:|---:|---|
| Precision@5 | **0.4667** | **46.67%** | Average proportion of top-five retrieved records that are relevant |
| Recall@5 | **0.7333** | **73.33%** | Average proportion of labelled relevant records retrieved in the top five |
| MRR | **1.0000** | **100%** | First relevant result ranked first for each query |
| HitRate@5 | **1.0000** | **100%** | Each query returned at least one relevant record in the top five |

### Per-query retrieval scores

| Test query | Relevant records in top 5 | Precision@5 | Recall@5 | Reciprocal Rank | Hit@5 |
|---|---:|---:|---:|---:|---|
| Engine oil leaks | 5 of 5 | **100%** | **20%** | 1.0000 | Yes |
| Engine overtemperature | 1 of 5 | **20%** | **100%** | 1.0000 | Yes |
| Spark plug fouling | 1 of 5 | **20%** | **100%** | 1.0000 | Yes |
| **Macro average** | — | **46.67%** | **73.33%** | **1.0000** | **100%** |

**Interpretation:** A relevant record appeared first for all three queries, and every query had at least one relevant record in its top five. Precision varied across queries, showing that some retrieved records were not labelled relevant. For the oil-leak query, 5 of 25 labelled relevant records were retrieved, giving 20% recall.

**Limitation:** This benchmark contains only three labelled questions. Results are preliminary and depend on manually assigned relevance labels. A larger benchmark is needed before making broad performance claims.

## 3. Generated Answer Quality — Human Review

Three generated answers were checked against original MaintNet records. Each dimension was rated from 1 (poor) to 5 (excellent).

### Per-question human-review scores

| Evaluation question | Factual grounding / 5 | Citation support / 5 | Relevance / 5 | Completeness / 5 |
|---|---:|---:|---:|---:|
| Engine oil leaks | 5 | 5 | 5 | 3 |
| Engine overtemperature | 5 | 5 | 5 | 5 |
| Spark plug fouling | 5 | 5 | 5 | 4 |
| **Average** | **5.00** | **5.00** | **5.00** | **4.00** |

### Overall human-review score

| Measure | Result |
|---|---:|
| Questions reviewed | **3** |
| Review dimensions | **4** |
| Average score | **4.75 / 5** |
| Percentage of maximum possible score | **95%** |

The overall score is the arithmetic average of the four reviewer-assigned dimensions. It is not automated answer accuracy, model confidence or a statistically validated quality estimate.

## 4. Citation Integrity

| Check | Result |
|---|---:|
| Example API responses with `citation_integrity_pass = true` | **3 of 3** |
| Returned pass rate for these example responses | **100%** |

This describes the citation-integrity field returned by the three example API responses. It does not prove that every answer statement is semantically supported by its source. Semantic support was reviewed separately for the three example questions.

## 5. Combined Evaluation Summary

| Evaluation area | Sample size | Metric | Result |
|---|---:|---|---:|
| RUL prediction | 100 test engines | MAE | **17.6482 cycles** |
| RUL prediction | 100 test engines | RMSE | **25.7810 cycles** |
| RUL prediction | 100 test engines | R² Score | **0.6151** |
| RAG retrieval | 3 questions | Precision@5 | **46.67%** |
| RAG retrieval | 3 questions | Recall@5 | **73.33%** |
| RAG retrieval | 3 questions | MRR | **1.0000** |
| RAG retrieval | 3 questions | HitRate@5 | **100%** |
| Human answer review | 3 answers | Average review score | **4.75 / 5** |
| Citation integrity | 3 example responses | Returned pass status | **3 / 3** |

**Important:** These are separate metrics for different tasks. Do not interpret the 95% human-review score or 100% retrieval hit rate as overall AeroMind AI accuracy. The RAG and human-review samples are small preliminary evaluations.

## How It Works

### RUL prediction

1. Load NASA C-MAPSS FD001 sensor data.
2. Preprocess sensor measurements.
3. Create 30-cycle sequences.
4. Pass sequences to the LSTM regression model.
5. Compare predicted RUL with the supplied test-set labels.

### Maintenance-record question answering

1. User submits a question about historical maintenance records.
2. FAISS performs semantic retrieval.
3. BM25 performs lexical retrieval.
4. RRF combines the rankings.
5. CrossEncoder reranks candidate records.
6. Selected records are supplied to the Groq-hosted LLM.
7. The API returns an answer with source record references.

## Getting Started

### Requirements

- Python version supported by the project dependencies.
- `uv` installed.
- Access to the required datasets.
- Groq API key for LLM-based question answering.

### Installation

```powershell
git clone https://github.com/Ravinuthala-Venkata-Siva-Prasad/AeroMind-AI.git
cd AeroMind-AI
uv sync
```

Set the API key in the current PowerShell session. Do not commit API keys:

```powershell
$env:GROQ_API_KEY = "YOUR_GROQ_API_KEY"
```

Start the FastAPI application using the entry point configured in the repository.

When the application is running:

| Resource | Local URL |
|---|---|
| Web application | `http://127.0.0.1:8000/app/` |
| API documentation | `http://127.0.0.1:8000/api/docs` |
| Health check | `http://127.0.0.1:8000/api/health` |

## Continuous Integration (CI)

GitHub Actions is configured to run the existing CI workflow for pushes and pull requests targeting the `main` branch.

The current CI workflow:

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs `uv`.
4. Installs locked project and development dependencies.
5. Runs the automated test suite with Pytest.
6. Builds the Docker image.

**Verified CI status:**
- Local automated tests: **7 tests passed**.
- GitHub Actions CI workflow: **successful**.
- Docker image build in GitHub Actions: **successful**.

The deployment script `scripts/deploy_ec2.sh` has also been added to the repository. Its presence in GitHub does not mean that automated deployment has been activated or tested yet.

## AWS Infrastructure and Deployment Status

AeroMind AI is hosted on an AWS EC2 Ubuntu instance and managed through AWS Systems Manager (SSM).

| Component | Current status |
|---|---|
| AWS EC2 instance | **Configured** |
| AWS Region | `ap-southeast-2` (Sydney) |
| EC2 instance ID | `i-0a7efed36f62937ae` |
| SSM Agent | **Installed and running** |
| SSM managed-node registration | **Online** |
| Existing Docker application | **Running** |
| Application health endpoint | **HTTP 200 OK** |
| GitHub OIDC identity provider in AWS IAM | **Created** |
| GitHub deployment IAM role | **Created** |
| SSM deployment policy attached to role | **Attached** |
| GitHub Actions OIDC authentication test | **Pending** |
| Automated deployment through GitHub Actions and SSM | **Pending** |
| Post-deployment health check from workflow | **Pending** |

The EC2 application currently runs in Docker as `aeromind-ai`, with port `8000` mapped to the host. The application health endpoint is `/api/health`. The EC2 project directory is `/home/ubuntu/AeroMind-AI`.

The EC2 `.env` file contains runtime configuration, including the Groq API key. It must remain on the EC2 instance and must not be committed to GitHub or printed in workflow logs.

### GitHub OIDC configuration

An AWS IAM OIDC identity provider has been created for:

`https://token.actions.githubusercontent.com`

A dedicated IAM role has also been created for the AeroMind AI GitHub repository:

`arn:aws:iam::316992254617:role/AeroMindGitHubDeployRole`

The role trust policy is restricted to the repository `Ravinuthala-Venkata-Siva-Prasad/AeroMind-AI` and its `main` branch. An inline policy granting the role SSM command and command-status permissions for the EC2 deployment has been attached.

**Important:** The AWS OIDC provider, IAM role, and role policy are configured. However, GitHub Actions has not yet completed an OIDC role-assumption test, and the automated SSM deployment workflow has not yet been enabled and verified. Therefore, continuous deployment is still in progress.

## Deployment Workflow (Planned)

The intended deployment flow is:

```text
Push to main
     |
     v
GitHub Actions
     |
     v
Run tests and build Docker image
     |
     v
Authenticate to AWS using GitHub OIDC
     |
     v
Assume AeroMindGitHubDeployRole
     |
     v
Send deployment command through AWS SSM
     |
     v
Update application on EC2
     |
     v
Restart Docker container
     |
     v
Verify /api/health
```

The deployment workflow must run only after the CI job succeeds and only for pushes to `main`. Pull requests should run CI checks but should not deploy to EC2.

## Reproduce the Evaluation

Start the API, then run:

```powershell
uv run python reports/evaluate_aeromind.py `
    --base-url "http://127.0.0.1:8000" `
    --rul-ground-truth "data/raw/CMAPSSData/RUL_FD001.txt" `
    --rag-dataset "data/evaluation/rag_dataset.csv" `
    --top-k 5 `
    --timeout 120 `
    --output "reports/evaluation/aeromind_metrics.json"
```

The RAG evaluation CSV must contain `question` and `relevant_record_ids` columns.

## Evaluation Files

| File | Purpose |
|---|---|
| `reports/evaluate_aeromind.py` | Evaluation script |
| `reports/evaluation/aeromind_metrics.json` | Combined evaluation output |
| `data/evaluation/rag_dataset.csv` | RAG questions and relevant record IDs |
| `data/evaluation/end_to_end_hybrid_rag/human_answer_quality_review_template.csv` | Per-question human review |
| `data/evaluation/end_to_end_hybrid_rag/human_evaluation_summary.csv` | Average human-review scores |
| `data/evaluation/end_to_end_hybrid_rag/citation_integrity_summary.csv` | Citation-integrity summary |

## Datasets

- **NASA C-MAPSS FD001:** used for RUL prediction.
- **MaintNet:** used for historical maintenance-record retrieval and answer generation.

Check the original dataset licences and redistribution terms before publishing dataset files in this repository.

## Limitations and Future Work

- Expand the RAG benchmark beyond three questions.
- Independently review and version relevance labels.
- Compare FAISS-only, BM25-only, hybrid retrieval and reranking.
- Add multiple human reviewers and a documented scoring rubric.
- Fix generated-answer text-encoding issues.
- Evaluate claim-level support for cited answer statements.
- Compare the RUL model against baseline models and evaluate additional C-MAPSS subsets.

## Scope and Safety

AeroMind AI is an educational and research prototype. It is not certified or approved for aviation maintenance decisions. Model predictions and generated summaries may be incomplete or incorrect. Real aircraft maintenance must rely on approved maintenance documentation and appropriately authorized aviation professionals.

## Author

**Ravinuthala Venkata Siva Prasad**

- GitHub: [Profile](https://github.com/Ravinuthala-Venkata-Siva-Prasad)
- Repository: [AeroMind-AI](https://github.com/Ravinuthala-Venkata-Siva-Prasad/AeroMind-AI)
- LinkedIn: [Profile](https://www.linkedin.com/in/ravinuthala-venkata-siva-prasad/) 

---
