"""
RAG LangGraph Multi-Collection System
-----------------------------------
Simplified & cleaned-up single-file implementation of:
- Qdrant admin wrapper (QdrantDB)
- Admin & User Agents (LangGraph nodes)
- Multi-collection RAG pipeline
- Metadata-preserving PDF ingestion
- LLM synthesis via Portkey proxied OpenAI endpoint
"""

import os
from dotenv import load_dotenv
from typing import List, Dict, Optional, Any, TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
try:
    from langchain_community.document_loaders import PyPDFLoader  # preferred
except Exception:
    try:
        from langchain.document_loaders import PyPDFLoader  # fallback
    except Exception:
        PyPDFLoader = None
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct
from langchain_qdrant import QdrantVectorStore

load_dotenv()

# --- constants (kept from original file) ---
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
if not QDRANT_URL or not QDRANT_API_KEY:
    raise RuntimeError("Missing QDRANT_URL or QDRANT_API_KEY in environment.")

# New: pull base_url and llm_model from environment (with sensible defaults)
BASE_URL = os.getenv("BASE_URL")
LLM_MODEL = "gpt-4.1-nano-2025-04-14"

EMBEDDING_MODEL = "text-embedding-ada-002-2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVER_K = 5

custom_headers = {
    "x-portkey-api-key": os.getenv("x_portkey_api_key"),
    "CF-Access-Client-Id": os.getenv("CF_Access_Client_Id"),
    "CF-Access-Client-Secret": os.getenv("CF_Access_Client_Secret")
}

# ---------------------------------------------------------------------
# Class-based RAG Agent
# ---------------------------------------------------------------------
class RAGAgent:
    def __init__(
        self,
        qdrant_url: str = QDRANT_URL,
        qdrant_api_key: str = QDRANT_API_KEY,
        embedding_model: str = EMBEDDING_MODEL,
        llm_model: str = "gpt-4.1-nano-2025-04-14",
        retriever_k: int = RETRIEVER_K,
        portkey_headers: Optional[Dict[str, str]] = None,
    ):
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.retriever_k = retriever_k
        self.portkey_headers = portkey_headers or custom_headers

        # clients
        self.qdrant_client = QdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key)

        # self.llm = ChatOpenAI(
        #     openai_api_key="unused",
        #     base_url="https://waf-us.aigw.galileo.roche.com/v1",
        #     model=self.llm_model,
        #     default_headers=self.portkey_headers,
        #     request_timeout=30,
        # )

        # self.embeddings = OpenAIEmbeddings(
        #     openai_api_key="unused",
        #     base_url="https://waf-us.aigw.galileo.roche.com/v1",
        #     default_headers=self.portkey_headers,
        #     model=self.embedding_model,
        #     request_timeout=30,
        # )

        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            request_timeout=30,
        )

        self.llm = ChatOpenAI(
            model="gpt-5-nano",
            request_timeout=30,
        )

        # compile LangGraph app on init
        self.app = self._build_graph()

    # -----------------------
    # Qdrant helper
    # -----------------------
    class QdrantDB:
        def __init__(self, client: QdrantClient, collection_name: Optional[str] = None):
            self.client = client
            self.collection_name = collection_name

        def set_collection(self, name: str, recreate: bool = False):
            self.collection_name = name
            exists = self.client.collection_exists(name)
            if recreate and exists:
                self.client.delete_collection(name)
            if not exists or recreate:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
                )
                print(f"✅ Collection ready: {name}")

    # -----------------------
    # PDF load & split
    # -----------------------
    def load_pdf(self, pdf_path: str) -> List[Document]:
        if PyPDFLoader is None:
            raise ImportError(
                "PyPDFLoader is not available. Install required packages:\n"
                "  python -m pip install langchain-community pypdf\n"
                "or add these to pyproject.toml and reinstall the project."
            )
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        print(f"✅ Loaded {len(pages)} pages from {pdf_path}")
        return pages

    def split_pages_preserving_metadata(self, pages: List[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        all_chunks: List[Document] = []
        for i, page in enumerate(pages, start=1):
            chunks = splitter.split_text(page.page_content)
            for j, chunk in enumerate(chunks, start=1):
                all_chunks.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            **(page.metadata or {}),
                            "page_number": i - 1,
                            "chunk_id": j,
                            "source": page.metadata.get("source", os.path.basename(page.metadata.get("source", ""))),
                        },
                    )
                )
        return all_chunks

    # -----------------------
    # Ingest
    # -----------------------
    def admin_ingest_document(self, pdf_path: str, collection_name: str, recreate: bool = False) -> str:
        if not os.path.exists(pdf_path):
            return f"❌ File not found: {pdf_path}"

        qdb = self.QdrantDB(self.qdrant_client)
        qdb.set_collection(collection_name, recreate=recreate)

        pages = self.load_pdf(pdf_path)
        chunks = self.split_pages_preserving_metadata(pages)

        if not chunks:
            return "⚠️ No chunks created from the PDF."

        QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            url=self.qdrant_url,
            api_key=self.qdrant_api_key,
            collection_name=collection_name,
            distance="Cosine",
        )

        return f"✅ Ingested {len(chunks)} chunks into collection '{collection_name}' (recreate={recreate})."

    # -----------------------
    # Retrieval & RAG
    # -----------------------
    def get_retriever(self, collection_name: str):
        store = QdrantVectorStore.from_existing_collection(
            embedding=self.embeddings,
            url=self.qdrant_url,
            api_key=self.qdrant_api_key,
            collection_name=collection_name,
        )
        return store.as_retriever(search_type="similarity", search_kwargs={"k": self.retriever_k})

    def run_rag_query(self, collection_name: str, query: str, use_llm: bool = True, max_context_chars: int = 8000) -> str:
        try:
            try:
                collections = [c.name for c in self.qdrant_client.get_collections().collections]
            except Exception:
                collections = None

            if collections is not None and collection_name not in collections:
                return f"❌ Collection '{collection_name}' not found in Qdrant."

            retriever = self.get_retriever(collection_name)
            docs = retriever.invoke(query)
            if not docs:
                return "ℹ️ No relevant information found."

            snippets = []
            for i, doc in enumerate(docs, 1):
                meta = getattr(doc, "metadata", {}) or {}
                src = meta.get("source", "Unknown")
                page = meta.get("page_number", "?")
                score = getattr(doc, "score", None)
                preview = (doc.page_content or "").strip().replace("\n", " ")
                if len(preview) > 400:
                    preview = preview[:400] + "…"
                snippets.append({"id": i, "source": src, "page": page, "score": score, "preview": preview, "full": doc.page_content})

            if not use_llm:
                out_lines = []
                for s in snippets:
                    out_lines.append(f"[{s['id']}] {s['source']} page={s['page']}{' score=' + format(s['score'], '.4f') if s['score'] is not None else ''}\n{s['preview']}")
                return "\n\n---\n\n".join(out_lines)

            context_parts = []
            for s in snippets:
                context_parts.append(f"[{s['id']}] source={s['source']} page={s['page']}\n{s['full']}")
            context = "\n\n".join(context_parts)
            if len(context) > max_context_chars:
                context = context[:max_context_chars] + "\n\n…[truncated for token safety]"

            prompt = (
                "You are an assistant that must answer based ONLY on the provided document excerpts. "
                "Do NOT use any outside knowledge, do NOT guess, and do NOT invent facts. "
                "If the answer cannot be found exactly in the excerpts, say 'Not found in context.' "
                "Cite excerpts by bracketed numbers like [1], [2] in your answer.\n\n"
                "Context excerpts:\n\n"
                f"{context}\n\n"
                f"User question: {query}\n\n"
                "Instructions:\n"
                "- Answer concisely and reference excerpts using [n].\n"
                "- If multiple excerpts support your answer, cite them all (e.g. [1],[3]).\n"
                "- If the context contradicts itself, say so and list conflicting excerpts.\n"
                "- If the question asks for an opinion or speculative reasoning, explicitly label it as opinion and still ground claims in the excerpts.\n"
                "- Keep the final answer under 300 words if possible.\n"
            )

            response = self.llm.invoke([{"role": "user", "content": prompt}])
            answer = getattr(response, "content", None) or str(response)

            provenance_lines = []
            for s in snippets:
                provenance_lines.append(f"{s['id']}. source={s['source']} page={s['page']}{' score=' + format(s['score'], '.4f') if s['score'] is not None else ''}")

            final = f"{answer.strip()}\n\nSources:\n" + "\n".join(provenance_lines)
            return final

        except Exception as e:
            return f"❌ RAG query failed: {type(e).__name__}: {e}"

    # -----------------------
    # LangGraph wiring
    # -----------------------
    def _build_graph(self):
        AgentGraphState = TypedDict("AgentGraphState", {"role": str, "mode": str, "collection_name": str, "document": Optional[str], "query": Optional[str], "recreate": Optional[bool], "use_llm": Optional[bool], "answer": Optional[str]}, total=False)
        graph = StateGraph(AgentGraphState)

        # nodes that capture self by closure
        def ingest_node(state):
            cname = state.get("collection_name")
            doc = state.get("document")
            if not cname or not doc:
                state["answer"] = "❌ Missing collection_name or document path."
                return state
            state["answer"] = self.admin_ingest_document(pdf_path=doc, collection_name=cname, recreate=state.get("recreate", False))
            return state

        def query_node(state):
            cname = state.get("collection_name")
            query = state.get("query")
            if not cname or not query:
                state["answer"] = "❌ Missing collection_name or query text."
                return state
            state["answer"] = self.run_rag_query(collection_name=cname, query=query, use_llm=state.get("use_llm", True))
            return state

        def route_condition(state):
            role = state.get("role", "").upper()
            mode = state.get("mode", "").upper()
            if role == "ADMIN" and mode == "INGEST":
                print("🔀 Routing → ingest_node")
                return "ingest_node"
            if mode == "QUERY":
                print("🔀 Routing → query_node")
                return "query_node"
            print(f"⚠️ Invalid route: role={role}, mode={mode}")
            return END

        graph.add_node("route", lambda s: s)
        graph.add_node("ingest_node", ingest_node)
        graph.add_node("query_node", query_node)

        graph.add_conditional_edges("route", route_condition, {"ingest_node": "ingest_node", "query_node": "query_node", END: END})
        graph.add_edge("ingest_node", END)
        graph.add_edge("query_node", END)
        graph.set_entry_point("route")
        return graph.compile()

    # -----------------------
    # Demo runner (keeps previous interactive flow)
    # -----------------------
    def run_demo(self):
        import json, time

        demo_states = [
            {
                "label": "Admin Ingest — Load Stock Market PDF",
                "state": {
                    "role": "ADMIN",
                    "mode": "INGEST",
                    "collection_name": "HiVal-Advisors-LLP-Case-Study",
                    "document": "/workspaces/rag-ai-agent/data/HiVal-Advisors-LLP-Case-Study.pdf",
                    "recreate": True,
                },
            },
            {
                "label": "User Query — Tesla Share Details",
                "state": {
                    "role": "USER",
                    "mode": "QUERY",
                    "collection_name": "Stock_Market_Performance_2024",
                    "query": "Give me share details of Tesla",
                    "use_llm": True,
                },
            },
        ]

        while True:
            print("\n📚 Available Demo Scenarios:")
            for i, demo in enumerate(demo_states):
                print(f"  [{i}] {demo['label']}")
            print("  [g] Generate & Display Graph Image")
            print("  [q] Quit")

            choice = input("\n👉 Choose a demo number to run: ").strip().lower()
            if choice in ("q", "quit", "exit"):
                print("\n👋 Exiting demo. Goodbye!")
                break

            if choice == "g":
                print("\n🧩 Generating LangGraph diagram...")
                try:
                    png_bytes = self.app.get_graph().draw_mermaid_png()
                    graph_img_path = "langgraph_workflow.png"
                    with open(graph_img_path, "wb") as f:
                        f.write(png_bytes)
                    print(f"✅ Graph image saved to: {graph_img_path}")
                    try:
                        from IPython.display import Image, display  # type: ignore
                        display(Image(data=png_bytes))
                    except Exception:
                        print("ℹ️ Image display not supported in this terminal.")
                except Exception as e:
                    print(f"❌ Unable to generate graph image: {e}")
                continue

            if not choice.isdigit() or int(choice) >= len(demo_states):
                print("❌ Invalid choice. Please enter a valid number.")
                continue

            index = int(choice)
            selected_demo = demo_states[index]
            state = selected_demo["state"]

            print(f"\n▶ Running Demo #{index}: {selected_demo['label']}")
            print(json.dumps(state, indent=2))

            start = time.time()
            result = self.app.invoke(state)
            end = time.time()

            print("\n💬 Result:")
            print("───────────────────────────────")
            print(result.get("answer", "❌ No answer"))
            print("───────────────────────────────")
            print(f"⏱️  Execution time: {round(end - start, 2)}s")


# -----------------------------------------------------------------------------
# Entrypoint (instantiates class and runs demo if executed directly)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    agent = RAGAgent()
    agent.run_demo()
