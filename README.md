# Multi-Agent Research Assistant

Research Desk is an original portfolio prototype that turns a research question into an evidence-linked report. Four specialized stages coordinate through LangGraph, using an actual MCP server/client connection for retrieval. The app includes an offline synthetic demonstration and optional live-web + LLM mode.

## Architecture

```mermaid
flowchart TD
    UI[Research Desk UI] --> API[FastAPI]
    API --> P[Planner]
    P --> R[Researcher]
    R <-->|MCP stdio| M[Evidence tools]
    M --> D[Synthetic notes or Tavily]
    R --> W[Writer]
    W --> V[Reviewer]
    V -->|One bounded retry| W
    V -->|Valid citations or insufficient evidence| F[Final report]
```

- **Planner:** chooses search scope; live mode uses a LangChain prompt and JSON parser.
- **Researcher:** calls the MCP search tool over stdio, deduplicates and IDs evidence.
- **Writer:** synthesizes findings with source IDs using an LLM in live mode; demo mode returns deterministic synthetic notes.
- **Reviewer:** verifies citation shape and IDs, with one revision allowed in live mode; invalid claims are withheld.

## Run locally (Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn research_assistant.api:app --reload
```

Open http://localhost:8000. Interactive REST documentation is at http://localhost:8000/docs.

### Optional live mode

Copy `.env.example` to `.env`, set your own OPENAI_API_KEY and TAVILY_API_KEY, and optionally adjust OPENAI_MODEL. Restart the server and enable Live web + AI. Calls may incur provider charges. Do not send confidential questions or publish API keys. The demo uses no external service and does not claim to verify real-world facts.

### Test

```bash
python -m pytest -q
```

### Docker

```bash
docker build -t research-desk .
docker run --rm -p 127.0.0.1:8000:8000 research-desk
# Optional live mode: add --env-file .env before the image name
```

## Publish to your own GitHub

Create a new empty GitHub repository named `multi-agent-research-assistant` (do not initialize it with a README). In this project folder, run:

```bash
git init
git add .
git commit -m "Initial research assistant prototype"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/multi-agent-research-assistant.git
git push -u origin main
```

## Limitations and roadmap

- This is a local prototype, not a production service. No authentication, rate limiting, durable database, or cross-session memory. Keep the server bound to localhost; do not expose live mode publicly without access controls and cost limits.
- Live results use snippets, not independently verified full documents. Citation checks are structural, not semantic entailment tests.
- Four stage-specific agents are orchestrated as nodes; demo behavior is deterministic, not LLM-powered.
- Live provider calls require credentials. The CI suite exercises the local MCP path and mocked provider responses.
- Next: claim-level entailment evaluation, persistent research runs, approval checkpoint, telemetry, deployment and authentication.
