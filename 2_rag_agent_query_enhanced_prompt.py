# =====================================================================
# 🧠 RAG LangGraph — Query-Only Agent (Class-Based Version)
# =====================================================================
"""
Reusable, modular, class-based implementation of a Retrieval-Augmented Generation
LangGraph Agent with optional auto collection selection and LLM answer synthesis.

Features:
- Auto-select relevant Qdrant collections
- Retrieve from multiple collections simultaneously
- Generate context-grounded LLM answers
- Clean class encapsulation for easy reuse

Author: Jay Kotadiya
Version: 1.0
"""

import os
import json
import numpy as np
from typing import TypedDict, List, Optional, Any
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from langgraph.graph import StateGraph, END
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from common.agent_prompt import DEFAULT_RAG_PROMPT_TEMPLATE
# ---------------------------------------------------------------------
# 1. Shared Graph State
# ---------------------------------------------------------------------
class AgentGraphState(TypedDict, total=False):
    mode: str
    collection_name: List[str]
    query: Optional[str]
    use_llm: bool
    retrieved_docs: Optional[List[Any]]
    answer: Optional[str]
    error: Optional[str]


# ---------------------------------------------------------------------
# 2. RAGQueryAgent Definition
# ---------------------------------------------------------------------
class RAGQueryAgent:
    """Encapsulates all configuration, graph building, and node logic."""

    def __init__(
        self,
        qdrant_url: str,
        qdrant_api_key: str,
        base_url: str,
        portkey_headers: dict,
        llm_model: str = "gpt-5-nano",
        embedding_model: str = "text-embedding-3-small",
        retriever_k: int = 5,
    ):
        # Core configs
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.retriever_k = retriever_k

        # Initialize clients
        self.qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

        self.embeddings = OpenAIEmbeddings(
            openai_api_key="unused",
            base_url=base_url,
            default_headers=portkey_headers,
            model="text-embedding-ada-002-2",
            request_timeout=30,
        )

        self.llm = ChatOpenAI(
            openai_api_key="unused",
            base_url=base_url,
            model="gpt-4.1-nano-2025-04-14",
            default_headers=portkey_headers,
            request_timeout=30,
        )

        # self.embeddings = OpenAIEmbeddings(
        #     model=embedding_model,
        #     request_timeout=30,
        # )

        # self.llm = ChatOpenAI(
        #     model=llm_model,
        #     request_timeout=30,
        # )
        # Compile LangGraph on initialization
        self.app = self._build_graph()

    # -----------------------------------------------------------------
    # 🔍 Utility: Auto Collection Selector
    # -----------------------------------------------------------------
    def _auto_select_collections(self, query: str, top_k: int = 2) -> List[str]:
        """Find most relevant collections using embedding similarity."""
        collections = [c.name for c in self.qdrant_client.get_collections().collections]
        if not collections:
            return []

        query_vec = self.embeddings.embed_query(query)
        scores = []

        for name in collections:
            try:
                results = self.qdrant_client.query_points(
                    collection_name=name,
                    query=query_vec,
                    limit=3,
                )
                if results and results.points:
                    avg_score = np.mean([p.score for p in results.points])
                    scores.append((name, avg_score))
            except Exception:
                continue

        if not scores:
            return []

        scores.sort(key=lambda x: x[1], reverse=True)
        return [name for name, _ in scores[:top_k]]

    # -----------------------------------------------------------------
    # 🧩 Node: Input Validation
    # -----------------------------------------------------------------
    def _validate_input(self, state: AgentGraphState) -> AgentGraphState:
        query = state.get("query")
        if not query or not query.strip():
            state["error"] = "❌ Missing query text."
            return state

        # Normalize collection list
        if "collection_name" not in state or not isinstance(state["collection_name"], list):
            state["collection_name"] = []

        state.setdefault("use_llm", True)
        state.setdefault("retrieved_docs", [])
        return state

    # -----------------------------------------------------------------
    # 🗂️ Node: Auto Collection Selection
    # -----------------------------------------------------------------
    def _select_collections(self, state: AgentGraphState) -> AgentGraphState:
        try:
            query = state["query"]
            selected = self._auto_select_collections(query)
            if not selected:
                state["error"] = "⚠️ No relevant collections found."
            else:
                state["collection_name"] = selected
        except Exception as e:
            state["error"] = f"❌ Auto-selection failed: {e}"
        return state

    # -----------------------------------------------------------------
    # 📚 Retrieval Utility
    # -----------------------------------------------------------------
    def _get_retriever(self, collection_name: str):
        store = QdrantVectorStore.from_existing_collection(
            embedding=self.embeddings,
            url=self.qdrant_url,
            api_key=self.qdrant_api_key,
            collection_name=collection_name,
        )
        return store.as_retriever(search_type="similarity", search_kwargs={"k": self.retriever_k})

    # -----------------------------------------------------------------
    # 🔎 Node: Retrieve Data
    # -----------------------------------------------------------------
    def _retrieve_data(self, state: AgentGraphState) -> AgentGraphState:
        """
        🔍 Retrieve relevant documents from valid Qdrant collections.
        Returns standardized snippets for downstream LLM synthesis.
        """

        query = state.get("query", "")
        collection_names = state.get("collection_name", [])

        # -------------------------------------------------
        # 1. Validate inputs
        # -------------------------------------------------
        if not query or not collection_names:
            state["error"] = "❌ Missing query or collection names."
            return state

        # -------------------------------------------------
        # 2. Fetch available Qdrant collections
        # -------------------------------------------------
        try:
            existing = [c.name for c in self.qdrant_client.get_collections().collections]
        except Exception as e:
            state["error"] = f"❌ Failed to fetch existing collections: {e}"
            return state

        valid = [c for c in collection_names if c in existing]
        invalid = [c for c in collection_names if c not in existing]

        if not valid:
            state["error"] = f"❌ None of the requested collections exist: {collection_names}"
            return state

        # -------------------------------------------------
        # 3. Collect results via LangChain retrievers
        # -------------------------------------------------
        all_docs = []
        for cname in valid:
            try:
                retriever = self._get_retriever(cname)
                docs = retriever.invoke(query)
                for d in docs:
                    meta = getattr(d, "metadata", {}) or {}
                    d.metadata = {**meta, "collection": cname}
                all_docs.extend(docs)
            except Exception as e:
                print(f"⚠️ Retrieval failed for {cname}: {type(e).__name__} - {e}")

        if not all_docs:
            state["retrieved_docs"] = []
            state["invalid_collections"] = invalid
            state["all_collections"] = valid
            return state

        # -------------------------------------------------
        # 4. Prepare structured snippets
        # -------------------------------------------------
        snippets = []
        for i, doc in enumerate(all_docs, 1):
            if not hasattr(doc, "page_content"):
                continue

            meta = getattr(doc, "metadata", {}) or {}
            snippets.append({
                "id": i,
                "collection": meta.get("collection", "Unknown"),
                "source": meta.get("source", "Unknown"),
                "page": meta.get("page_number", "?"),
                "score": getattr(doc, "score", None),
                "full": doc.page_content,
            })

        # Sort by descending similarity score
        snippets = sorted(snippets, key=lambda x: (x["score"] or 0), reverse=True)

        # -------------------------------------------------
        # 5. Update state
        # -------------------------------------------------
        state["retrieved_docs"] = snippets
        state["invalid_collections"] = invalid
        state["all_collections"] = valid

        return state

    # -----------------------------------------------------------------
    # 💬 Node: Generate LLM Answer
    # -----------------------------------------------------------------
    def _generate_answer(self, state: AgentGraphState) -> AgentGraphState:
        """
        🧠 Use LLM to synthesize a final, factual answer from retrieved snippets.
        - Builds context with provenance (collection, page, source)
        - Enforces factual grounding (no guessing)
        - Truncates long contexts safely
        - Appends source provenance to final answer
        """

        # -------------------------------------------------
        # 1. Early exit if prior error
        # -------------------------------------------------
        if state.get("error"):
            return state

        snippets = state.get("retrieved_docs", [])
        invalid_collections = state.get("invalid_collections", [])
        query = state.get("query", "")
        use_llm = state.get("use_llm", True)

        # -------------------------------------------------
        # 2. Handle empty retrieval results
        # -------------------------------------------------
        if not snippets:
            state["answer"] = "ℹ️ No relevant information found in available collections."
            return state

        # -------------------------------------------------
        # 3. Build context for LLM
        # -------------------------------------------------
        # max_context_chars = 6000  # safety limit for long contexts

        context_parts = [
            f"[{i+1}] {s.get('collection','?')} | {s.get('source','?')} p={s.get('page','?')}\n"
            f"{s.get('text', s.get('full',''))}"
            for i, s in enumerate(snippets)
        ]
        context = "\n\n".join(context_parts)

        # if len(context) > max_context_chars:
        #     context = context[:max_context_chars] + "\n\n…[truncated]"

        # -------------------------------------------------
        # 4. LLM-based synthesis (if enabled)
        # -------------------------------------------------
        if use_llm:
            try:
                rag_chat_prompt = ChatPromptTemplate.from_messages([
                    ("user", DEFAULT_RAG_PROMPT_TEMPLATE),
                ])

                formatted_prompt = rag_chat_prompt.format_messages(
                    question=query,
                    context=context,
                    response_persona="business analyst",
                    user_locale="en",
                    response_style="concise"
                )
            except Exception as e:
                state["error"] = f"❌ Failed to format LLM prompt: {e}"
                return state

            # -------------------------------------------------
            # 4. Invoke the LLM for synthesis
            # -------------------------------------------------
            try:
                structured_response = self.llm.invoke(formatted_prompt)
                answer = getattr(structured_response, "content", None) or str(structured_response)
            except Exception as e:
                state["error"] = f"❌ LLM invocation failed: {e}"
                return state

            # prompt = (
            #     "You are a retrieval-augmented factual assistant. "
            #     "Use only the provided excerpts to answer. "
            #     "Do not guess or invent information. "
            #     "If the answer is not found, reply: 'Not found in context.' "
            #     "Cite relevant excerpts as [1], [2], etc.\n\n"
            #     f"Context:\n{context}\n\nUser Question: {query}\n\nAnswer:"
            # )

            # try:
            #     response = self.llm.invoke([{"role": "user", "content": prompt}])
            #     answer = getattr(response, "content", None) or str(response)
            # except Exception as e:
            #     answer = f"❌ LLM failed to generate answer: {e}"

        else:
            # Direct retrieval mode (no synthesis)
            answer = context[:1000] + "\n\n(Direct retrieved text shown above)"

        # -------------------------------------------------
        # 5. Provenance Summary
        # -------------------------------------------------
        provenance = "\n".join(
            f"[{i+1}] {s.get('collection','?')} | {s.get('source','?')} p={s.get('page','?')} "
            + (f"score={s.get('score',0):.4f}" if s.get("score") else "")
            for i, s in enumerate(snippets)
        )

        msg = answer.strip()
        if invalid_collections:
            msg += f"\n\n⚠️ Skipped non-existent collections: {', '.join(invalid_collections)}"

        # state["answer"] = f"{msg}\n\nSources:\n{provenance}"
        state["answer"] = answer
        return state

    # -----------------------------------------------------------------
    # 🔀 Routing Condition
    # -----------------------------------------------------------------
    @staticmethod
    def _route_condition(state: AgentGraphState) -> str:
        if state.get("error"):
            return "end"
        if not state.get("collection_name"):
            return "collection_not_present"
        return "collection_present"

    # -----------------------------------------------------------------
    # 🧩 Build LangGraph
    # -----------------------------------------------------------------
    def _build_graph(self):
        graph = StateGraph(AgentGraphState)

        graph.add_node("validate_input", self._validate_input)
        graph.add_node("select_collections", self._select_collections)
        graph.add_node("retrieve_data", self._retrieve_data)
        graph.add_node("generate_answer", self._generate_answer)

        graph.add_conditional_edges(
            "validate_input",
            self._route_condition,
            {
                "collection_not_present": "select_collections",
                "collection_present": "retrieve_data",
                "end": END,
            },
        )

        graph.add_edge("select_collections", "retrieve_data")
        graph.add_edge("retrieve_data", "generate_answer")
        graph.add_edge("generate_answer", END)
        graph.set_entry_point("validate_input")

        return graph.compile()

    # -----------------------------------------------------------------
    # 🚀 Public API: Invoke
    # -----------------------------------------------------------------
    def invoke(self, state: AgentGraphState) -> AgentGraphState:
        """Execute the agent graph for a given query state."""
        return self.app.invoke(state)


# ---------------------------------------------------------------------
# 3. 🧪 Example Usage
# ---------------------------------------------------------------------
if __name__ == "__main__":
    load_dotenv()

    portkey_headers = {
        "x-portkey-api-key": os.getenv("x_portkey_api_key"),
        "CF-Access-Client-Id": os.getenv("CF_Access_Client_Id"),
        "CF-Access-Client-Secret": os.getenv("CF_Access_Client_Secret"),
    }

    agent = RAGQueryAgent(
        qdrant_url=os.getenv("QDRANT_URL"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY"),
        base_url=os.getenv("BASE_URL"),
        portkey_headers=portkey_headers,
    )

    query_state = {
        "mode": "QUERY",
        "collection_name": [],
        "query": "List all company names covered in this document",
        "use_llm": True,
    }

    print("\n🚀 Running Class-Based RAG LangGraph Agent...\n")
    result = agent.invoke(query_state)

    print("───────────────────────────────")
    print("✅ Answer:\n", result.get("answer", "❌ No output"))
    print("───────────────────────────────")
