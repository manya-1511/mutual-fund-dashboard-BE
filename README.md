# Mutual Fund Recommender API

AI-driven mutual fund recommendation system using AMFI data, ML-based scoring, RAG explanations, and sentiment analysis.

## Tech Stack

- **FastAPI** — async REST API
- **AMFI + mfapi.in** — live NAV data
- **OpenAI** — embeddings (RAG) and LLM explanations
- **FAISS** — vector similarity search
- **NewsAPI** — sentiment analysis (optional)

---

## Local Development

### 1. Clone and set up environment

```bash
git clone <repo>
cd mutual-fund-dashboard
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY (required)
# NEWS_API_KEY is optional — sentiment returns neutral if not set
# AMFI Data URLs (no auth required - public data)
AMFI_NAV_URL=https://www.amfiindia.com/spages/NAVAll.txt
AMFI_SCHEME_MASTER_URL=https://www.amfiindia.com/spages/NAVAll.txt

# Application Settings
DATA_REFRESH_HOURS=24
VECTOR_STORE_PATH=./data/vector_store
AMFI_CACHE_PATH=./data/amfi_cache
```

### 3. Run the API

```bash
uvicorn app.main:app --reload --port 8000
```

API docs available at: http://localhost:8000/docs

---

## Production (Docker)

```bash
docker build -t mf-recommender .
docker run -p 8000:8000 --env-file .env mf-recommender
```

---

## Key Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/recommend` | Get top 3 fund recommendations |
| GET | `/api/v1/fund/{scheme_code}` | Fund detail + NAV history |
| POST | `/api/v1/analyze-portfolio` | Portfolio analysis |
| GET | `/api/v1/health` | Health check |

---

## Performance Notes

- First `/recommend` request fetches AMFI NAV data (~2–3 seconds on cold start)
- Subsequent requests use 24-hour cached NAV data (~3–8 seconds)
- NAV history fetches run concurrently across all candidate funds
- Sentiment is non-blocking — the API responds immediately, sentiment runs in background
