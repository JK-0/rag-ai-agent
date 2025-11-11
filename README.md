# rag-ai-agent

RAG LangGraph — an experiment repository for a Retrieval-Augmented Generation (RAG) agent

This repository contains simple example scripts and utilities to build and experiment with a RAG-style agent using LangChain, Qdrant, and related helper libraries. It includes small example entry scripts and a utility module for prompts.

## Highlights
- Small runnable examples: `0_rag_agent_query_plus_load_doc.py` and `1_rag_agent_query.py`
- Utilities under `util/` (prompt templates and helpers)
- Example data stored in `data/` (sample PDF used for testing/documentation)

## Requirements
- Python 3.10–3.12 (as specified in `pyproject.toml`)
- See `pyproject.toml` for pinned runtime and dev dependencies. Key packages used:
	- langchain, langgraph
	- qdrant-client
	- openai (or another LLM provider configured via LangChain)
	- fastapi / uvicorn (if you expose an API)

Install dependencies (recommended: inside a virtualenv):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

This will install runtime dependencies declared in `pyproject.toml`.

## Environment
Create a `.env` file or export environment variables required by your LLM / vector DB provider. Typical variables you may need:

- `OPENAI_API_KEY` — your OpenAI key (if using OpenAI)
- `QDRANT_URL`, `QDRANT_API_KEY` — if using a hosted Qdrant instance

The code examples read environment variables using standard practices (e.g., `python-dotenv`), so keep sensitive keys out of source control.

## Quick start — example runs

1. Load a document and query it (example)

```bash
python 0_rag_agent_query_plus_load_doc.py
```

2. Run a simple RAG query example

```bash
python 1_rag_agent_query.py
```

Each script contains inline comments to explain how documents are loaded, how embeddings / vector store are configured, and where to plug in your LLM provider credentials.

## Project layout

- `0_rag_agent_query_plus_load_doc.py` — example script that loads documents and performs a query (demo pipeline)
- `1_rag_agent_query.py` — simpler query script focusing on retrieval + generation
- `data/` — sample data (includes `HiVal-Advisors-LLP-Case-Study.pdf`)
- `util/agent_prompt.py` — prompt templates and utilities used by the examples
- `pyproject.toml` — project metadata and dependencies


## License
This project is provided under the MIT license (see `pyproject.toml`).