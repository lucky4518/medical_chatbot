from typing import TypedDict, List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from src.prompt import (
    query_rewrite_prompt,
    document_grading_prompt,
    answer_generation_prompt,
)


# ============================================================
# GRAPH STATE
# ============================================================

class GraphState(TypedDict):
    question: str
    rewritten_question: str
    documents: List[Document]
    answer: str
    relevant: bool
    retry_count: int


# ============================================================
# NODE 1: QUERY REWRITING
# ============================================================

def rewrite_query(state: GraphState, llm):

    question = state["question"]

    prompt = ChatPromptTemplate.from_template(
        query_rewrite_prompt
    )

    chain = prompt | llm

    response = chain.invoke({
        "question": question
    })

    return {
        "rewritten_question": response.content.strip(),
        "retry_count": state.get("retry_count", 0) + 1
    }


# ============================================================
# NODE 2: RETRIEVE DOCUMENTS
# ============================================================

def retrieve_documents(state: GraphState, retriever):

    query = state["rewritten_question"]

    documents = retriever.invoke(query)

    return {
        "documents": documents
    }


# ============================================================
# NODE 3: GRADE DOCUMENTS
# ============================================================

def grade_documents(state: GraphState, llm):

    question = state["question"]
    documents = state["documents"]

    # No documents retrieved
    if not documents:
        return {
            "relevant": False
        }

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = ChatPromptTemplate.from_template(
        document_grading_prompt
    )

    chain = prompt | llm

    response = chain.invoke({
        "question": question,
        "context": context
    })

    result = response.content.strip().upper()

    # Handle responses such as:
    # "YES"
    # "YES, the documents are relevant."
    relevant = result.startswith("YES")

    return {
        "relevant": relevant
    }


# ============================================================
# ROUTER: DOCUMENT GRADING
# ============================================================

def route_after_grading(state: GraphState):

    # Documents are relevant
    if state["relevant"]:
        return "generate"

    # Maximum 2 retrieval attempts
    if state.get("retry_count", 0) >= 2:
        return "generate"

    # Try rewriting the query
    return "rewrite"


# ============================================================
# NODE 4: GENERATE ANSWER
# ============================================================

def generate_answer(state: GraphState, llm):

    question = state["question"]
    documents = state["documents"]

    # If nothing useful was retrieved after retries
    if not documents:

        return {
            "answer": (
                "I could not find sufficient information "
                "in the medical knowledge base to answer "
                "your question."
            )
        }

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = ChatPromptTemplate.from_template(
        answer_generation_prompt
    )

    chain = prompt | llm

    response = chain.invoke({
        "question": question,
        "context": context
    })

    return {
        "answer": response.content.strip()
    }