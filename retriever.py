from typing import List
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from ingest import get_embeddings
from config import CHROMA_DIR, TOP_K

def get_vectorstore() -> Chroma:
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embeddings()
    )

def retrieve_relevant_docs(query: str, top_k: int = TOP_K) -> List[Document]:
    vectorstore = get_vectorstore()
    return vectorstore.similarity_search(query, k=top_k)

def format_context_for_prompt(docs: List[Document]) -> str:
    formatted = []
    for idx, doc in enumerate(docs, 1):
        source_name = doc.metadata.get("source", "Unknown").split("/")[-1].split("\\")[-1]
        page_num = doc.metadata.get("page", 1)
        formatted.append(f"[Doc {idx} | Source: {source_name} | Page: {page_num}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)