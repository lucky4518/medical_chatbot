from flask import Flask, render_template, request
from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from src.prompt import *
from typing import TypedDict
from langchain_core.documents import Document
import os


app = Flask(__name__)

load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["OPENROUTER_API_KEY"] = OPENROUTER_API_KEY


# --------------------------------------------------
# EMBEDDINGS
# --------------------------------------------------

embeddings = download_hugging_face_embeddings()


# --------------------------------------------------
# PINECONE
# --------------------------------------------------

index_name = "medical-chatbot"

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


# --------------------------------------------------
# LLM
# --------------------------------------------------

llm = ChatOpenAI(
    model="meta-llama/llama-3.3-70b-instruct",
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)


# ==================================================
# LANGGRAPH STATE
# ==================================================

class GraphState(TypedDict):
    question: str
    rewritten_question: str
    documents: list[Document]
    answer: str
    relevant: bool
    retry_count: int


# ==================================================
# NODE 1: REWRITE QUERY
# ==================================================

def rewrite_query(state: GraphState):

    question = state["question"]

    prompt = f"""
You are a medical search query optimizer.

Rewrite the user's question into a clear and precise
search query that will help retrieve relevant information
from a medical knowledge base.

Do not answer the question.
Only return the improved search query.

User question:
{question}
"""

    response = llm.invoke(prompt)

    return {
        "rewritten_question": response.content.strip(),
        "retry_count": state.get("retry_count", 0) + 1
    }


# ==================================================
# NODE 2: RETRIEVE DOCUMENTS
# ==================================================

def retrieve_documents(state: GraphState):

    query = state["rewritten_question"]

    documents = retriever.invoke(query)

    return {
        "documents": documents
    }


# ==================================================
# NODE 3: GRADE DOCUMENTS
# ==================================================

def grade_documents(state: GraphState):

    question = state["question"]
    documents = state["documents"]

    if not documents:
        return {
            "relevant": False
        }

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = f"""
You are evaluating retrieved documents for a medical
question-answering system.

Determine whether the provided context contains useful
information for answering the question.

Question:
{question}

Context:
{context}

Return ONLY one word:

YES
or
NO
"""

    response = llm.invoke(prompt)

    result = response.content.strip().upper()

    return {
        "relevant": result == "YES"
    }


# ==================================================
# ROUTER: AFTER DOCUMENT GRADING
# ==================================================

def route_after_grading(state: GraphState):

    if state["relevant"]:
        return "generate"

    # Prevent infinite query rewriting
    if state.get("retry_count", 0) >= 2:
        return "generate"

    return "rewrite"


# ==================================================
# NODE 4: GENERATE ANSWER
# ==================================================

def generate_answer(state: GraphState):

    question = state["question"]
    documents = state["documents"]

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "human",
                """
Answer the user's question using the provided
medical context.

If the answer cannot be found in the context,
clearly say that sufficient information is not
available in the provided knowledge base.

Context:
{context}

Question:
{question}
"""
            )
        ]
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    return {
        "answer": response.content
    }


# ==================================================
# BUILD LANGGRAPH
# ==================================================

workflow = StateGraph(GraphState)


workflow.add_node("rewrite", rewrite_query)
workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("grade", grade_documents)
workflow.add_node("generate", generate_answer)


# Starting point
workflow.add_edge(START, "rewrite")

# Rewrite → Retrieve
workflow.add_edge("rewrite", "retrieve")

# Retrieve → Grade
workflow.add_edge("retrieve", "grade")


# Grade → Generate OR Rewrite
workflow.add_conditional_edges(
    "grade",
    route_after_grading,
    {
        "generate": "generate",
        "rewrite": "rewrite"
    }
)


# Generate → End
workflow.add_edge("generate", END)


graph = workflow.compile()


# ==================================================
# FLASK ROUTES
# ==================================================

@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["GET", "POST"])
def chat():

    msg = request.form["msg"]

    print("Question:", msg)

    result = graph.invoke(
        {
            "question": msg,
            "rewritten_question": "",
            "documents": [],
            "answer": "",
            "relevant": False,
            "retry_count": 0
        }
    )

    print("Response:", result["answer"])

    return str(result["answer"])


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=8080,
        debug=True
    )
