# Enterprise RAG

Enterprise Agentic RAG for technical documentation. A FastAPI backend runs a LangGraph agent with NeMo Guardrails, Qdrant retrieval, and Jina reranking. A Streamlit UI chats with the API. Conversation memory lives in Postgres, and rate limiting uses Redis.

The assistant is scoped to Kubernetes, Intel hardware, and networking. Off-topic questions and jailbreak attempts are blocked before retrieval.

## Architecture

```
User → Streamlit UI → FastAPI /query
                         │
                         ├─ Guardrails (block or allow)
                         ├─ Planner (conversational vs retrieve)
                         ├─ Retriever → Qdrant → Jina rerank
                         └─ Responder (Groq)
```

| Component | Role |
| --- | --- |
| FastAPI | Query API, health checks, Prometheus metrics |
| LangGraph | Planner → retriever → responder, with thread memory |
| NeMo Guardrails | Off-topic and jailbreak filtering |
| Qdrant | Vector store for ingested documents |
| Jina | Embeddings (`jina-embeddings-v3`) and rerank (`jina-reranker-v3`) |
| Groq | Planner, responder, and guardrail LLM |
| Neon Postgres | LangGraph checkpointer |
| Upstash Redis | Rate-limit storage |
| Streamlit | Chat UI with sources and reasoning steps |
| Logfire / LangSmith | Tracing and observability |

## Prerequisites

- Python 3.11+
- Docker and Docker Compose (optional, for local containers)
- AWS CLI, `python3`, and `curl` (only for the AWS demo)
- API keys and service URLs listed below

Copy the example env file and fill in values:

```bash
cp .env.example .env
```

Required:

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Groq LLM |
| `GROQ_MODEL` | Chat model, default `openai/gpt-oss-120b` |
| `JINA_API_KEY` | Embeddings and rerank |
| `QDRANT_CLUSTER_ENDPOINT` or `QDRANT_URL` | Qdrant cluster URL |
| `QDRANT_API_KEY` | Qdrant API key |
| `NEON_DB_URL` | Postgres connection string for conversation memory |
| `UPSTASH_REDIS_URL` | Upstash Redis REST URL |
| `UPSTASH_REDIS_REST_TOKEN` | Upstash Redis token |

Optional:

| Variable | Purpose |
| --- | --- |
| `QDRANT_COLLECTION` | Collection name, default `enterprise_rag` |
| `RAG_API_KEY` | Bearer token for `/query`. Leave unset to disable auth in development |
| `RATE_LIMIT_PER_MINUTE` | Default `20` |
| `STRICT_STARTUP` | Fail startup if a dependency check fails |
| `LOGFIRE_TOKEN` | Pydantic Logfire |
| `LANGSMITH_API_KEY` | LangSmith tracing |
| `LANGSMITH_PROJECT` | LangSmith project name |
| `BACKEND_URL` | UI → API base URL. Local default is `http://localhost:8000` |

Never commit `.env`.

## Local setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install eval extras when you want to run the eval suite:

```bash
pip install -e ".[dev]"
```

Check that external services are reachable:

```bash
python -m app.services.health.connection_checker
```

### Ingest documents

Place source files under `DATA/`. Supported types: PDF, TXT, HTML, DOCX, PPTX.

```bash
python -m app.ingestion.processor DATA
```

Rebuild the collection from scratch:

```bash
python -m app.ingestion.processor DATA --wipe
```

`DATA/true_data` holds the Kubernetes and operations documents the agent is tuned for. `DATA/noisy_data` holds extra technical papers used as distractors.

### Run the API and UI

Terminal 1:

```bash
uvicorn app.main:app --reload --port 8000
```

Terminal 2:

```bash
streamlit run ui/app.py
```

- API: [http://localhost:8000](http://localhost:8000)
- UI: [http://localhost:8501](http://localhost:8501)
- OpenAPI docs: [http://localhost:8000/docs](http://localhost:8000/docs)

### Docker Compose

```bash
docker compose up --build
```

This starts Qdrant, the API, and the UI. The API still reads Qdrant, Postgres, Redis, and model keys from `.env`. Point `QDRANT_CLUSTER_ENDPOINT` at the local Qdrant service (`http://qdrant:6333`) if you want Compose Qdrant instead of a cloud cluster.

- API: [http://localhost:8000](http://localhost:8000)
- UI: [http://localhost:8501](http://localhost:8501)
- Qdrant: [http://localhost:6333](http://localhost:6333)

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Welcome message |
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe for Postgres, Redis, Qdrant, Jina, Logfire, and LangSmith |
| `POST` | `/query` | Ask the agent |
| `GET` | `/graph` | LangGraph diagram as PNG |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/docs` | OpenAPI UI |

Example query:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $RAG_API_KEY" \
  -d '{"query": "How do Kubernetes CronJobs work?", "thread_id": "demo-1"}'
```

Omit the `Authorization` header when `RAG_API_KEY` is unset. Reuse the same `thread_id` to keep conversation memory.

A successful response includes `answer`, `thought_process`, `status`, and `sources`. Guardrail blocks return a refusal in `answer` and skip retrieval.

## AWS demo

The demo stack runs on ECS Fargate in `ap-southeast-2`. Start and stop it with the scripts in `scripts/`.

```bash
aws login
./scripts/demo-start.sh
```

The start script creates a NAT Gateway and Application Load Balancer if needed, then runs one API task and one UI task. When it finishes it prints:

- API: `http://<alb-dns>`
- UI: `http://<alb-dns>/ui/`

`/ready` and the UI can take a few extra minutes after the script returns.

Stop billing when you are done:

```bash
./scripts/demo-stop.sh
```

Stop scales both services to zero and deletes the load balancer, NAT Gateway, and unused demo Elastic IPs. Secrets, images, the VPC, and empty ECS services stay in place so you can start again later.

NAT Gateway, ALB, and public IPs bill by the hour. Run `demo-stop.sh` after every demo session.

## CI/CD

- **CI** (`.github/workflows/ci.yml`): Ruff lint on `app` and `ui` for pushes and pull requests to `main` and `jina-embedding-model`.
- **CD** (`.github/workflows/cd.yml`): On pushes to `jina-embedding-model`, lint, build an ARM64 image, push to ECR, and deploy the API and UI services on ECS.

Local lint:

```bash
ruff check app ui
```

## Evaluation

With the API running on port 8000:

```bash
pip install -e ".[dev]"
streamlit run app/evals/app.py
```

The eval UI runs the golden dataset in `app/evals/golden_dataset.json` against `/query` and scores retrieval and answer quality.

## Project layout

```
app/                 FastAPI app, agent graph, ingestion, guardrails, evals
ui/                  Streamlit chat UI
DATA/                Source documents for ingestion
scripts/             AWS demo start/stop
.aws/                ECS task definition templates
.github/workflows/   CI and CD
Dockerfile           Shared image for API and UI
docker-compose.yml   Local Qdrant + API + UI
pyproject.toml       Runtime and dev dependencies
```

## Security notes

- Set `RAG_API_KEY` in any shared or production environment. Without it, `/query` is open.
- Keep secrets in `.env` locally and in AWS Secrets Manager for ECS. Do not commit them.
- Guardrails reduce off-topic and jailbreak traffic. They are a filter in front of the agent, not a substitute for API authentication.
