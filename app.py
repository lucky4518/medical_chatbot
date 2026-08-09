import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
from flask import Flask, render_template, request

from src.helper import download_hugging_face_embeddings
from src.graph import create_graph

from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler # <--- ADDED HERE

from dotenv import load_dotenv


app = Flask(__name__)


load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY is not set in .env")

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY is not set in .env")


embeddings = download_hugging_face_embeddings()


# ============================================================
# PINECONE
# ============================================================

index_name = "medical-chatbot"

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)


retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 3
    }
)


# ============================================================
# LLM
# ============================================================

llm = ChatOpenAI(
    model="meta-llama/llama-3.3-70b-instruct",
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    streaming=True,                                  # <--- ADDED HERE
    callbacks=[StreamingStdOutCallbackHandler()]     # <--- ADDED HERE
)


# ============================================================
# CREATE LANGGRAPH
# ============================================================

graph = create_graph(
    llm=llm,
    retriever=retriever
)


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def index():
    return render_template("chat.html")


# ============================================================
# CHAT ENDPOINT
# ============================================================

@app.route("/get", methods=["GET", "POST"])
def chat():

    msg = request.form["msg"]

    print("User Question:", msg)

    # Initial state for LangGraph
    initial_state = {
        "question": msg,
        "rewritten_question": "",
        "documents": [],
        "answer": "",
        "relevant": False,
        "retry_count": 0
    }

    # Run LangGraph
    result = graph.invoke(initial_state)

    answer = result["answer"]

    print("\nFinal Answer:", answer)

    return str(answer)


# ============================================================
# RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=8080,
        debug=True
    )