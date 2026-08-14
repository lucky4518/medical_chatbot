import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import streamlit as st
from dotenv import load_dotenv

from src.helper import download_hugging_face_embeddings
from src.graph import create_graph

from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Medical Chatbot",
    page_icon="🩺",
    layout="centered"
)

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not PINECONE_API_KEY:
    st.error("PINECONE_API_KEY is not set in .env")
    st.stop()

if not OPENROUTER_API_KEY:
    st.error("OPENROUTER_API_KEY is not set in .env")
    st.stop()


# ============================================================
# CSS
# ============================================================

st.markdown("""
<style>

/* ============================================================
   PAGE
============================================================ */

.stApp {
    background-color: #000000 !important;
}

.main {
    background-color: #000000 !important;
}

.block-container {
    max-width: 850px;
    padding-top: 30px;
    padding-bottom: 100px;
}

header {
    visibility: hidden;
}

footer {
    visibility: hidden;
}


/* ============================================================
   HEADER
============================================================ */

.chat-title-box {
    background: linear-gradient(135deg, #0f766e, #0e7490);
    padding: 18px 24px;
    border-radius: 18px 18px 0 0;
    color: white;
    margin-bottom: 15px;
}

.chat-title {
    font-size: 24px;
    font-weight: 700;
    color: yellow !important;
}

.chat-subtitle {
    font-size: 14px;
    margin-top: 3px;
    color: white !important;
    opacity: 0.85;
}


/* ============================================================
   ALL CHAT MESSAGES
============================================================ */

[data-testid="stChatMessage"] {
    border-radius: 14px;
    padding: 12px 16px;
    margin-bottom: 12px;
}


/* ============================================================
   ASSISTANT MESSAGE
============================================================ */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) {
    background-color: yellow !important;

    border: 1px solid #d4d400 !important;

    border-radius: 6px 18px 18px 18px !important;

    margin-right: 10%;
}


/* Assistant text */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stChatMessageContent"] {
    color: #000000 !important;
}


/* Assistant paragraph */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stChatMessageContent"] p {
    color: #000000 !important;

    font-size: 15px !important;

    line-height: 1.6 !important;
}


/* Assistant bold */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stChatMessageContent"] strong {
    color: #000000 !important;
}


/* Assistant list */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stChatMessageContent"] li {
    color: #000000 !important;
}


/* ============================================================
   USER MESSAGE
============================================================ */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {
    background-color: #0e7490 !important;

    margin-left: 20%;

    border-radius: 18px 6px 18px 18px !important;
}


/* User text */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) [data-testid="stChatMessageContent"],
[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) [data-testid="stChatMessageContent"] p {
    color: #ffffff !important;
}


/* ============================================================
   CHAT TEXT
============================================================ */

[data-testid="stChatMessageContent"] p {
    font-size: 15px;
    line-height: 1.6;
}


/* ============================================================
   INPUT
============================================================ */

[data-testid="stChatInput"] textarea {
    background-color: #111111 !important;

    color: #ffffff !important;

    border: 2px solid #0e7490 !important;

    border-radius: 14px !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #94a3b8 !important;
}


/* ============================================================
   SEND BUTTON
============================================================ */

[data-testid="stChatInput"] button {
    background-color: #0e7490 !important;

    color: white !important;

    border-radius: 10px !important;
}

</style>
""", unsafe_allow_html=True)
# ============================================================
# LOAD CHATBOT
# ============================================================

@st.cache_resource
def load_chatbot():

    embeddings = download_hugging_face_embeddings()

    docsearch = PineconeVectorStore.from_existing_index(
        index_name="medical-chatbot",
        embedding=embeddings
    )

    retriever = docsearch.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 3
        }
    )

    llm = ChatOpenAI(
        model="meta-llama/llama-3.3-70b-instruct",
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        streaming=False
    )

    graph = create_graph(
        llm=llm,
        retriever=retriever
    )

    return graph


# ============================================================
# LOAD
# ============================================================

with st.spinner("Loading Medical Chatbot..."):
    graph = load_chatbot()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="chat-title-box">
        <div class="chat-title">🩺 Medical Chatbot</div>
        <div class="chat-subtitle">Ask me anything!</div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! How can I help you with your medical questions today?"
        }
    ]


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    if message["role"] == "user":

        with st.chat_message("user"):
            st.write(message["content"])

    else:

        with st.chat_message("assistant"):
            st.write(message["content"])


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input("Type your message...")


# ============================================================
# PROCESS QUESTION
# ============================================================

if question:

    # User message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.write(question)

    # LangGraph state
    initial_state = {
        "question": question,
        "rewritten_question": "",
        "documents": [],
        "answer": "",
        "relevant": False,
        "retry_count": 0
    }

    # Get answer
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                result = graph.invoke(initial_state)

                answer = result["answer"]

            except Exception as e:

                answer = "Sorry, I encountered an error."

                st.error(str(e))

        st.write(answer)

    # Save response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )