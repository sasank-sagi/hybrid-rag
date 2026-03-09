# Hybrid Search RAG

A production-quality Retrieval-Augmented Generation (RAG) system that combines **dense semantic search** and **BM25 keyword search** via Reciprocal Rank Fusion (RRF), powered by Voyage AI, Qdrant, and Claude.

## Screenshots

**Upload & Ingest documents via the sidebar:**

![Upload and Ingest](assets/ui-ingest.png)

**Query an image — Claude Vision describes it at ingest, hybrid search retrieves it:**

![Image Query](assets/ui-query-image.png)

**Upload Failure- Due to Rate limiter**

If ingestion fails with a `RateLimitError` like this:

![PDF Query](assets/ui-query-pdf.png)

```
voyageai.error.RateLimitError: You have not yet added your payment method...
reduced rate limits of 3 RPM and 10K TPM
```

**This is a Voyage AI free-tier restriction**, not a bug in the code.

| Tier | Requests/min | Tokens/min | Batch size to use |
|------|-------------|-----------|-------------------|
| Free (no card) | 3 RPM | 10K TPM | 8 chunks |
| Paid (card added) | 300 RPM | 1M TPM | 128 chunks ✅ |

**Fix:**
1. Add a payment method at [dashboard.voyageai.com](https://dashboard.voyageai.com) (200M free tokens still apply — you won't be charged unless you exceed them)
2. Wait a few minutes for limits to update
3. Re-ingest your files

> The code in `src/embeddings/dense.py` is already configured for the paid tier (`_BATCH_SIZE = 128`). If you're on the free tier, temporarily set `_BATCH_SIZE = 8` and add `time.sleep(21)` between batches.


## Architecture

```
Documents (PDF / DOCX / TXT / CSV / Images)
        │
        ▼
   ┌─────────────────────────────────────┐
   │           Loaders                   │
   │  PDF→fitz  DOCX→python-docx        │
   │  TXT/CSV→raw  Image→Claude Vision  │
   └──────────────┬──────────────────────┘
                  │ chunks (text + metadata)
                  ▼
   ┌──────────────────────────────────────┐
   │           Embeddings                 │
   │  Dense: Voyage AI voyage-3 (1024d)  │
   │  Sparse: BM25Okapi SparseVector     │
   └──────────────┬───────────────────────┘
                  │
                  ▼
   ┌──────────────────────────────────────┐
   │     Qdrant (Docker) collection       │
   │  vectors: { dense, sparse }          │
   │  payload: text, source, page, …      │
   └──────────────────────────────────────┘
                  │ query time
                  ▼
   ┌──────────────────────────────────────┐
   │        Hybrid Search (RRF)           │
   │  Prefetch dense top-k×4             │
   │  Prefetch sparse top-k×4            │
   │  FusionQuery(RRF) → top-k           │
   └──────────────┬───────────────────────┘
                  │ retrieved chunks
                  ▼
   ┌──────────────────────────────────────┐
   │      Claude Generation               │
   │  Context + question → grounded answer│
   └──────────────────────────────────────┘
                  │
                  ▼
            Streamlit UI
```

## Why Hybrid Search?

| Method | Strength | Weakness |
|--------|----------|----------|
| Dense (semantic) | Finds conceptually similar text | Misses exact keywords/codes |
| BM25 (keyword) | Exact term matching | Misses paraphrased queries |
| **RRF Fusion** | **Best of both** | — |

RRF score = `Σ 1 / (60 + rank_i)` across both ranked lists.

## Setup

### Prerequisites
- Python 3.11+
- Docker

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/hybrid-rag.git
cd hybrid-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env and add your keys:
#   ANTHROPIC_API_KEY=sk-ant-...
#   VOYAGE_API_KEY=pa-...
```

### 3. Start Qdrant

```bash
docker compose up -d
# Verify: curl http://localhost:6333/healthz
```

## Usage

### Ingest documents (CLI)

```bash
python ingest.py --files report.pdf notes.txt diagram.png
```

This will:
1. Load and chunk each file
2. Fit BM25 on the corpus → save `sparse_vocab.json`
3. Embed with Voyage AI (dense) + BM25 (sparse)
4. Upsert into Qdrant

### Query with Streamlit UI

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), upload files via the sidebar, click **Ingest**, then ask questions.

### Direct Python usage

```python
from src.retrieval.searcher import HybridSearcher
from src.generation.rag import RAGPipeline

searcher = HybridSearcher()
results = searcher.search("What is the revenue for Q3?")

rag = RAGPipeline()
output = rag.answer("What is the revenue for Q3?", results)
print(output["answer"])
```

## Project Structure

```
hybrid-rag/
├── docker-compose.yml         # Qdrant service
├── requirements.txt
├── .env.example
├── ingest.py                  # CLI ingestion
├── app.py                     # Streamlit UI
└── src/
    ├── config.py              # Pydantic settings
    ├── loaders/
    │   ├── text_loader.py     # .txt, .md, .csv
    │   ├── pdf_loader.py      # PyMuPDF
    │   ├── docx_loader.py     # python-docx
    │   └── image_loader.py    # Claude Vision
    ├── embeddings/
    │   ├── dense.py           # Voyage AI voyage-3
    │   └── sparse.py          # BM25 SparseVector
    ├── vectorstore/
    │   ├── client.py          # Qdrant client + collection
    │   └── indexer.py         # Upsert PointStructs
    ├── retrieval/
    │   └── searcher.py        # Hybrid RRF search
    └── generation/
        └── rag.py             # Claude answer generation
```

## Key Design Decisions

- **Voyage AI asymmetric embeddings**: Documents use `input_type="document"`, queries use `input_type="query"` — this is critical for retrieval quality.
- **Qdrant native RRF**: We use Qdrant's `Prefetch` + `FusionQuery(RRF)` — no custom fusion code needed.
- **Token-based chunking**: `tiktoken` ensures consistent chunk sizes regardless of language.
- **Claude Vision at ingest**: Images are described once at ingest time; the description is what gets embedded and retrieved.

## License

MIT
