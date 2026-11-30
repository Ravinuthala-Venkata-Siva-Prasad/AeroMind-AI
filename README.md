# AeroMind AI — Aircraft Predictive Maintenance Research Platform

AeroMind AI combines two research workflows:

1. **Remaining Useful Life (RUL):** a PyTorch LSTM trained on NASA C-MAPSS FD001 sensor sequences.
2. **Historical maintenance-record search:** a Hybrid RAG pipeline over 6,169 MaintNet records using FAISS, BM25, weighted Reciprocal Rank Fusion, CrossEncoder reranking, and Groq answer generation.

The project includes seven research notebooks, trained model artifacts, the FAISS index and metadata, a FastAPI backend, and an HTML/CSS/JavaScript frontend.

> **Safety boundary:** This is a research/portfolio demonstration. RUL output is a model estimate on the NASA C-MAPSS FD001 test split, not a live aircraft sensor reading. MaintNet answers summarize historical records only. Neither output is approved maintenance data, an instruction, an airworthiness determination, or authorization to return an aircraft to service.

## 1. Project layout

```text
AeroMind-AI/
├── data/
│   ├── raw/CMAPSSData/
│   ├── raw/maintenance_nlp/
│   ├── processed/maintenance_nlp/
│   ├── evaluation/
│   └── processed/
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   └── js/app.js
├── models/
│   ├── trained/
│   ├── rag/faiss_index/
│   ├── hybrid_rag/
│   └── nlp/
├── notebooks/                 # 01–07 research notebooks
├── src/aeromind/
│   ├── api/                    # FastAPI app and routes
│   ├── core/                   # settings and paths
│   ├── schemas/                # request/response validation
│   └── services/               # RUL, RAG, combined services
├── tests/
├── .env.example
├── pyproject.toml
└── README.md
```

## 2. Requirements

- Windows 10/11 or Linux
- Python 3.11
- `uv`
- Groq API key for generated RAG answers
- Internet access on first run so Sentence Transformers and CrossEncoder models can be downloaded and cached

The project was developed with a GPU-capable PyTorch environment. CPU fallback is supported, though first-time model loading and reranking may be slower.

## 3. Environment setup (PowerShell)

Open PowerShell in the project root:

```powershell
uv sync --dev
Copy-Item .env.example .env
notepad .env
```

Add your own Groq key to `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
APP_ENV=development
DEBUG=false
```

Do not commit `.env` or share it in a ZIP. If a key was previously included in an uploaded archive, revoke it and create a replacement key.

## 4. Start the application

```powershell
$env:PYTHONPATH = "src"
uv run uvicorn aeromind.api.main:app --app-dir src --host 127.0.0.1 --port 8000 --reload
```

Open:

- Frontend: http://127.0.0.1:8000/app/
- API documentation: http://127.0.0.1:8000/api/docs
- ReDoc: http://127.0.0.1:8000/api/redoc
- Health: http://127.0.0.1:8000/api/health

The first RUL request loads the checkpoint and scaler. The first RAG request loads the embedding model, FAISS index, BM25 corpus, CrossEncoder and Groq client. First-time RAG loading can take a while because model weights may need to download.

## 5. API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | API health |
| GET | `/api/info` | Application information |
| GET | `/api/predict/status` | RUL artifact status |
| POST | `/api/predict/rul` | FD001 test-engine RUL estimate |
| GET | `/api/rag/status` | Hybrid RAG artifact status |
| POST | `/api/rag/query` | Search and summarize MaintNet records |
| POST | `/api/maintenance/insights` | Run RUL and RAG together |

### RUL request

```json
{
  "engine_id": 1
}
```

The API selects the final 30 observed cycles for that engine in `data/raw/CMAPSSData/test_FD001.txt`, applies the saved scaler and feature order, and runs the saved LSTM checkpoint. Valid demo engine IDs are 1–100.

### RAG request

```json
{
  "question": "Which historical maintenance records report engine oil leaks?",
  "top_k": 5
}
```

The service reproduces the Notebook 07 flow: dense FAISS retrieval, BM25 retrieval, weighted RRF, CrossEncoder reranking, Groq generation and record-ID integrity checking.

### Combined request

```json
{
  "engine_id": 1,
  "question": "Which historical maintenance records report engine oil leaks?",
  "top_k": 5
}
```

The combined route calls the RUL and RAG services independently and returns both outputs. It does not infer a causal relationship between the selected engine's RUL and the historical MaintNet records.

## 6. Run tests

In a second PowerShell terminal from the project root:

```powershell
$env:PYTHONPATH = "src"
uv run pytest -q
```

These tests cover route availability, frontend serving and request validation. They do not replace full model integration testing or expert review of generated answers.

## 7. Manual smoke tests

```powershell
# RUL status
Invoke-RestMethod http://127.0.0.1:8000/api/predict/status

# RUL prediction
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/predict/rul `
  -ContentType "application/json" `
  -Body '{"engine_id":1}'

# RAG query
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/rag/query `
  -ContentType "application/json" `
  -Body '{"question":"Which historical maintenance records report engine oil leaks?","top_k":5}'
```

## 8. Evaluation notes

- FD001 test metrics from Notebook 02: MAE about 17.65 cycles, RMSE about 25.78 cycles, R² about 0.615, and NASA score about 15,963. These are benchmark results, not operational guarantees.
- Hybrid RAG retrieval was evaluated with a small manually labelled query set. Reported recall/precision values are exploratory and should not be presented as broad production performance claims.
- `citation_integrity_pass` verifies that cited record IDs are present in the retrieved source set. It does **not** prove that every generated sentence is semantically supported. Use human review for factual grounding, citation support, relevance, completeness and unsupported claims.

## 9. Troubleshooting

**`ModuleNotFoundError: aeromind`**

```powershell
$env:PYTHONPATH = "src"
```

Run Uvicorn with `--app-dir src` as shown above.

**RAG status says not ready**

Check that these files exist:

- `models/rag/faiss_index/maintnet_faiss.index`
- `models/rag/faiss_index/maintnet_metadata.csv`
- `models/hybrid_rag/hybrid_rag_config.json`

Also confirm `.env` contains a valid `GROQ_API_KEY`.

**RUL status says not ready**

Check that these files exist:

- `models/trained/aeromind_fd001_lstm.pth`
- `models/trained/aeromind_fd001_dl_scaler.joblib`
- `models/trained/aeromind_fd001_dl_features.joblib`
- `data/raw/CMAPSSData/test_FD001.txt`

**Port 8000 is busy**

```powershell
uv run uvicorn aeromind.api.main:app --app-dir src --port 8001 --reload
```

Then open `http://127.0.0.1:8001/app/`.

## 10. Research notebooks

The `notebooks/` directory contains the seven-step learning and experimentation workflow:

1. Machine Learning
2. Deep Learning
3. NLP
4. Generative AI
5. RAG
6. Hybrid RAG
7. End-to-End Hybrid RAG

The backend is a deployment layer over the saved notebook artifacts; notebooks do not need to be retrained to run inference when all saved artifacts are present.
