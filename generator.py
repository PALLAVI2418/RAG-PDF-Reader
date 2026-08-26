import os
from typing import Dict, Any
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from retriever import retrieve_relevant_docs, format_context_for_prompt
from config import GROQ_API_KEY, LLM_MODEL_NAME

SYSTEM_PROMPT = """You are an accurate, contextual assistant. Answer the user's question using ONLY the provided reference documents below.
If the context does not contain enough information to answer the question, state: "I cannot find the answer based on the provided documents."
Do not invent information. Reference document sources where applicable.

Context:
{context}"""

prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}")
])

def generate_rag_response(question: str) -> Dict[str, Any]:
    retrieved_docs = retrieve_relevant_docs(question)
    
    if not retrieved_docs:
        return {
            "answer": "No relevant documents found. Please upload a document first.",
            "sources": []
        }
    
    context_str = format_context_for_prompt(retrieved_docs)
    
    llm = ChatGroq(
        model=LLM_MODEL_NAME or "llama-3.1-8b-instant",
        temperature=0.0,
        groq_api_key=GROQ_API_KEY
    )
    
    rag_chain = prompt_template | llm | StrOutputParser()
    answer = rag_chain.invoke({"context": context_str, "question": question})
    
    return {
        "answer": answer,
        "sources": [
            {
                "source": doc.metadata.get("source", "Unknown").split("/")[-1].split("\\")[-1],
                "page": doc.metadata.get("page", 1),
                "content": doc.page_content
            }
            for doc in retrieved_docs
        ]
    }