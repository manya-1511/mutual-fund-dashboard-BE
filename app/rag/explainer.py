import hashlib
import json
import os
import pickle
from typing import Dict, List, Optional

import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import get_settings
from app.rag.document_builder import DocumentBuilder

RAG_SCHEMA_VERSION = "v1"
RAG_META_FILE = "rag_meta.json"


class SimpleFAISSStore:
    """
    Lightweight FAISS vector store without the langchain-community dependency.
    Provides similarity search for RAG retrieval.
    """

    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.index = None
        self.texts: List[str] = []
        self.metadatas: List[Dict] = []
        self.dimension: Optional[int] = None

    @classmethod
    def from_documents(cls, documents, embeddings) -> "SimpleFAISSStore":
        if not FAISS_AVAILABLE:
            raise RuntimeError("faiss-cpu is not installed. Run: pip install faiss-cpu")

        store = cls(embeddings)
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        vectors = [embeddings.embed_query(text) for text in texts]
        vectors_np = np.array(vectors, dtype="float32")

        store.dimension = vectors_np.shape[1]
        store.index = faiss.IndexFlatL2(store.dimension)
        store.index.add(vectors_np)
        store.texts = texts
        store.metadatas = metadatas

        return store

    def as_retriever(self, search_kwargs=None):
        k = (search_kwargs or {}).get("k", 3)
        store = self

        class SimpleRetriever:
            def get_relevant_documents(self, query: str):
                if not FAISS_AVAILABLE or store.index is None or store.index.ntotal == 0:
                    return []

                query_vector = np.array(
                    [store.embeddings.embed_query(query)], dtype="float32"
                )
                k_actual = min(k, store.index.ntotal)
                _, indices = store.index.search(query_vector, k_actual)

                results = []
                for idx in indices[0]:
                    if idx < len(store.texts):
                        results.append(type("Document", (), {
                            "page_content": store.texts[idx],
                            "metadata": store.metadatas[idx] if idx < len(store.metadatas) else {},
                        })())
                return results

        return SimpleRetriever()

    def save_local(self, path: str):
        if not FAISS_AVAILABLE:
            return
        os.makedirs(path, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "store.pkl"), "wb") as f:
            pickle.dump({
                "texts": self.texts,
                "metadatas": self.metadatas,
                "dimension": self.dimension,
            }, f)

    @classmethod
    def load_local(
        cls,
        path: str,
        embeddings,
        allow_dangerous_deserialization: bool = False,
    ) -> "SimpleFAISSStore":
        if not FAISS_AVAILABLE:
            raise RuntimeError("faiss-cpu is not installed.")

        store = cls(embeddings)
        index_path = os.path.join(path, "index.faiss")
        store_path = os.path.join(path, "store.pkl")

        if os.path.exists(index_path):
            store.index = faiss.read_index(index_path)

        if os.path.exists(store_path):
            with open(store_path, "rb") as f:
                data = pickle.load(f)
                store.texts = data.get("texts", [])
                store.metadatas = data.get("metadatas", [])
                store.dimension = data.get("dimension")

        return store


class SimpleRetrievalQA:
    """
    Minimal RetrievalQA: retrieves context documents and sends them to the LLM.
    """

    def __init__(self, llm, retriever, prompt):
        self.llm = llm
        self.retriever = retriever
        self.prompt = prompt

    def invoke(self, inputs: Dict) -> Dict:
        query = inputs.get("query", "")
        docs = self.retriever.get_relevant_documents(query)
        context = "\n\n".join(doc.page_content for doc in docs)
        prompt_text = self.prompt.format(context=context, question=query)

        response = self.llm.invoke(prompt_text)
        if hasattr(response, "content"):
            return {"result": response.content}
        return {"result": str(response)}


class RAGExplainer:
    """
    Retrieval-Augmented Generation explainer for fund suitability and risk analysis.
    Embeddings and vector stores are lazy-loaded — nothing heavy runs at init time.
    """

    def __init__(self):
        self.settings = get_settings()
        self.doc_builder = DocumentBuilder()

        os.environ.setdefault("OPENAI_API_KEY", self.settings.OPENAI_API_KEY)

        self.embeddings: Optional[OpenAIEmbeddings] = None
        self.llm: Optional[ChatOpenAI] = None
        self.vector_store: Optional[SimpleFAISSStore] = None
        self.qa_chain: Optional[SimpleRetrievalQA] = None

    def _initialize_embeddings(self) -> bool:
        if self.embeddings is not None:
            return True
        if not FAISS_AVAILABLE:
            return False
        try:
            self.embeddings = OpenAIEmbeddings()
            return True
        except Exception:
            return False

    def _initialize_llm(self):
        if self.llm is None:
            self.llm = ChatOpenAI(temperature=0.3, model="gpt-4o-mini")

    def _fingerprint_funds(self, funds_list: List[Dict]) -> str:
        payload = [
            {
                "scheme_code": f.get("scheme_code"),
                "scheme_name": f.get("scheme_name"),
                "category": f.get("category"),
                "cagr_3y": f.get("cagr_3y"),
                "volatility": f.get("volatility"),
                "sharpe_ratio": f.get("sharpe_ratio"),
            }
            for f in funds_list
        ]
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _load_rag_meta(self, path: str) -> Optional[Dict]:
        try:
            with open(path, "r") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

    def _save_rag_meta(self, path: str, meta: Dict):
        try:
            with open(path, "w") as f:
                json.dump(meta, f, indent=2)
        except OSError:
            pass

    def build_vector_store(self, funds_list: List[Dict], force_rebuild: bool = False):
        if not self._initialize_embeddings():
            return

        os.makedirs(self.settings.VECTOR_STORE_PATH, exist_ok=True)
        vector_store_path = os.path.join(self.settings.VECTOR_STORE_PATH, "faiss_index")
        meta_path = os.path.join(self.settings.VECTOR_STORE_PATH, RAG_META_FILE)

        current_hash = self._fingerprint_funds(funds_list)
        meta = self._load_rag_meta(meta_path)

        rebuild = force_rebuild
        if not meta:
            rebuild = True
        elif (
            meta.get("schema_version") != RAG_SCHEMA_VERSION
            or meta.get("funds_hash") != current_hash
        ):
            rebuild = True

        if not rebuild and os.path.exists(vector_store_path):
            try:
                self.vector_store = SimpleFAISSStore.load_local(
                    vector_store_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
            except Exception:
                rebuild = True

        if rebuild or self.vector_store is None:
            documents = self.doc_builder.build_documents_for_embedding(funds_list)
            self.vector_store = SimpleFAISSStore.from_documents(documents, self.embeddings)
            self.vector_store.save_local(vector_store_path)
            self._save_rag_meta(meta_path, {
                "schema_version": RAG_SCHEMA_VERSION,
                "funds_hash": current_hash,
            })

        self._build_qa_chain()

    def _build_qa_chain(self):
        self._initialize_llm()

        prompt_template = (
            "You are a professional mutual fund investment advisor.\n\n"
            "Use ONLY the information provided in the context below.\n"
            "If the information is insufficient, say so clearly.\n\n"
            "Context:\n{context}\n\n"
            "Question:\n{question}\n\n"
            "Provide a clear, factual explanation focusing on:\n"
            "- fund suitability\n"
            "- performance metrics\n"
            "- risk characteristics\n\n"
            "Answer:\n"
        )

        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"],
        )

        self.qa_chain = SimpleRetrievalQA(
            llm=self.llm,
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 3}),
            prompt=prompt,
        )

    def explain_fund_suitability(self, fund_metrics: Dict, user_profile: Dict) -> str:
        query = (
            f"Explain why {fund_metrics.get('scheme_name')} "
            f"(category: {fund_metrics.get('category')}) is suitable for an investor "
            f"with {user_profile.get('risk_appetite')} risk appetite, "
            f"{user_profile.get('investment_term')} year investment horizon, "
            f"and goal of {user_profile.get('investment_goal')}. "
            "Consider CAGR, volatility, and Sharpe ratio."
        )

        if self.qa_chain:
            try:
                result = self.qa_chain.invoke({"query": query})
                return result.get("result", "").strip()
            except Exception:
                pass

        return self._generate_basic_explanation(fund_metrics, user_profile)

    def _generate_basic_explanation(self, fund_metrics: Dict, user_profile: Dict) -> str:
        category = fund_metrics.get("category", "this")
        risk_appetite = user_profile.get("risk_appetite", "moderate")
        term = user_profile.get("investment_term", 0)

        explanation = (
            f"This {category} fund aligns with your {risk_appetite.lower()} risk profile "
            f"and {term}-year investment horizon. "
        )

        cagr = fund_metrics.get("cagr_3y")
        if cagr is not None:
            explanation += f"It has delivered a {cagr:.1f}% 3-year CAGR, indicating consistent performance. "

        volatility = fund_metrics.get("volatility", 0)
        if volatility < 10:
            explanation += "Low volatility suggests stable returns suitable for conservative investors. "
        elif volatility < 18:
            explanation += "Moderate volatility aligns well with your risk tolerance. "
        else:
            explanation += "Higher volatility is acceptable given your long-term horizon. "

        return explanation

    def generate_risk_analysis(self, fund_metrics: Dict) -> Dict:
        volatility = fund_metrics.get("volatility", 0)
        max_dd = fund_metrics.get("max_drawdown", 0)
        sharpe = fund_metrics.get("sharpe_ratio", 0)

        if volatility < 10:
            risk_level = "Low"
        elif volatility < 18:
            risk_level = "Moderate"
        else:
            risk_level = "High"

        if sharpe and sharpe > 1:
            risk_adjusted = f"Strong Sharpe ratio of {sharpe:.2f} indicates excellent risk-adjusted performance."
        elif sharpe and sharpe > 0.5:
            risk_adjusted = f"Sharpe ratio of {sharpe:.2f} suggests reasonable compensation for risk taken."
        else:
            risk_adjusted = "Risk-adjusted returns are relatively weak."

        if risk_level == "Low":
            verdict = f"This is a {risk_level.lower()} risk fund. Suitable for conservative investors."
        elif risk_level == "Moderate":
            verdict = f"This is a {risk_level.lower()} risk fund. Appropriate for balanced investors."
        else:
            verdict = f"This is a {risk_level.lower()} risk fund. Best suited for aggressive investors with long horizons."

        return {
            "risk_level": risk_level,
            "volatility_assessment": (
                f"Volatility of {volatility:.1f}% indicates {risk_level.lower()} price fluctuations."
            ),
            "drawdown_assessment": (
                f"Maximum drawdown of {max_dd:.1f}% reflects the fund's downside exposure during market stress."
            ),
            "risk_adjusted_return": risk_adjusted,
            "overall_assessment": verdict,
        }