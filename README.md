# 🏥 Medical Chatbot — RAG with LangGraph

An AI-powered medical question-answering chatbot built using **Retrieval-Augmented Generation (RAG)**, **LangChain**, **LangGraph**, **Pinecone**, **Hugging Face embeddings**, and **Llama 3.3**.

The system retrieves relevant information from a medical knowledge base before generating an answer, reducing the chance of unsupported or hallucinated responses.

---

## 🚀 Overview

The Medical Chatbot is designed to answer medical questions using information retrieved from a curated medical PDF knowledge base.

Instead of directly asking an LLM to answer a question from its internal knowledge, the application follows a structured RAG workflow:

```text
User Question
      ↓
Query Rewriting
      ↓
Semantic Retrieval
      ↓
Document Relevance Grading
      ↓
Relevant?
   ↙       ↘
 No         Yes
 ↓           ↓
Rewrite     Generate Answer
 ↓           ↓
Retrieve   LLM Response
      \       /
       \     /
         ↓
       Answer
```

The application uses **LangGraph** to control this workflow and allows the system to retry retrieval when the initially retrieved documents are not sufficiently relevant.

---

## ✨ Key Features

* 🔎 **Retrieval-Augmented Generation (RAG)**
* 🧠 **Semantic search** using Hugging Face embeddings
* 🗄️ **Pinecone vector database** for efficient similarity search
* 🔄 **Query rewriting** for better retrieval
* ✅ **LLM-based document relevance grading**
* 🔁 **Automatic retrieval retry** when documents are not relevant
* 🕸️ **LangGraph workflow orchestration**
* 🤖 **Llama 3.3 70B Instruct** through OpenRouter
* 📄 **PDF-based medical knowledge base**
* 🌐 **Flask web application**
* ⚡ **Streaming LLM support**
* 🔐 Environment-variable based API key management

---

## 🧠 Architecture

The chatbot follows a multi-stage RAG pipeline.

### 1. Document Ingestion

Medical PDF documents are loaded from the `data/` directory using `PyPDFLoader`.

```text
Medical PDF
    ↓
PDF Loader
    ↓
Document Extraction
```

The project uses `DirectoryLoader` to automatically load PDF files from the data directory.

---

### 2. Text Chunking

The extracted documents are divided into smaller chunks using `RecursiveCharacterTextSplitter`.

Current configuration:

```text
Chunk Size:    500
Chunk Overlap: 20
```

This allows the retrieval system to search smaller, semantically meaningful pieces of the medical document.

---

### 3. Embedding Generation

Each document chunk is converted into a vector representation using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

These embeddings allow the system to perform semantic similarity search rather than relying only on keyword matching.

---

### 4. Vector Storage

The generated embeddings are stored in **Pinecone**.

The project creates the `medical-chatbot` index using:

```text
Dimension: 384
Metric: cosine
Cloud: AWS
Region: us-east-1
```

The same vector index is later loaded by the Flask application for retrieval.

---

## 🔄 LangGraph RAG Workflow

One of the main improvements over a simple RAG pipeline is the use of **LangGraph** for workflow control.

The graph contains four main nodes:

```text
START
  ↓
Rewrite Query
  ↓
Retrieve Documents
  ↓
Grade Documents
  ↓
 ┌─────────────────┐
 │ Relevant?       │
 └─────────────────┘
     ↓        ↓
    YES       NO
     ↓        ↓
 Generate   Rewrite Query
     ↓        ↑
    END      └── Retry
```

### Query Rewriting

The original user question is first rewritten into a clearer search query optimized for the medical knowledge base.

This helps improve retrieval when the user's question is ambiguous or poorly phrased.

### Document Retrieval

The rewritten query is sent to the Pinecone retriever.

The application currently retrieves the top **3** similar documents.

### Document Grading

The retrieved documents are passed to the LLM, which determines whether the retrieved context is actually relevant to the user's question.

If the documents are not relevant, the system can rewrite the query and attempt retrieval again.

### Retry Mechanism

The graph allows a maximum of **two retrieval attempts** before proceeding to answer generation.

This provides a basic form of retrieval correction instead of blindly generating an answer from poor context.

---

## 🤖 LLM

The chatbot uses:

```text
Model: meta-llama/llama-3.3-70b-instruct
Provider: OpenRouter
```

The model is accessed through LangChain's `ChatOpenAI` interface using OpenRouter's API endpoint.

The answer-generation prompt instructs the model to:

* Use only the retrieved medical context
* Avoid inventing medical information
* Admit when sufficient information is unavailable
* Avoid unsupported certainty
* Keep responses concise

---

## 🛠️ Tech Stack

| Technology            | Purpose                         |
| --------------------- | ------------------------------- |
| Python                | Core programming language       |
| Flask                 | Web application/backend         |
| LangChain             | LLM and RAG framework           |
| LangGraph             | RAG workflow orchestration      |
| Pinecone              | Vector database                 |
| Hugging Face          | Text embeddings                 |
| Sentence Transformers | Semantic embeddings             |
| OpenRouter            | LLM API                         |
| Llama 3.3 70B         | Answer generation               |
| PyPDF                 | PDF document processing         |
| HTML/CSS              | Frontend                        |
| dotenv                | Environment variable management |

The project's current dependency file includes LangChain, LangGraph, Flask, Sentence Transformers, PyPDF, Pinecone and related integrations.

---

## 📁 Project Structure

```text
medical_chatbot/
│
├── app.py
├── app2.py
├── requirements.txt
├── setup.py
├── store_index.py
│
├── data/
│   └── Medical_book.pdf
│
├── research/
│
├── src/
│   ├── __init__.py
│   ├── helper.py
│   ├── graph.py
│   ├── nodes.py
│   └── prompt.py
│
├── static/
│   └── ...
│
├── templates/
│   └── chat.html
│
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/lucky4518/medical_chatbot.git
cd medical_chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the root directory:

```env
PINECONE_API_KEY=your_pinecone_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
```

The application validates both API keys during startup.

**Never commit your `.env` file or API keys to GitHub.**

---

## 🗄️ Build the Vector Database

Before running the chatbot for the first time, create the Pinecone vector index from the medical PDF:

```bash
python store_index.py
```

This process:

```text
Medical PDF
    ↓
Extract Text
    ↓
Filter Metadata
    ↓
Split Into Chunks
    ↓
Generate Embeddings
    ↓
Store Embeddings
    ↓
Pinecone
```

The indexing script automatically creates the `medical-chatbot` Pinecone index if it does not already exist.

---

## ▶️ Run the Application

Start the Flask application:

```bash
python app.py
```

The application runs on:

```text
http://localhost:8080
```

The Flask server is configured to listen on port `8080`.

---

## 💬 How a Query Is Processed

For example, if the user asks:

```text
What are the symptoms of diabetes?
```

The system processes the query as follows:

```text
"What are the symptoms of diabetes?"
                ↓
        Query Rewriting
                ↓
   Optimized medical search query
                ↓
       Pinecone Retrieval
                ↓
        Top 3 Documents
                ↓
       Document Grading
                ↓
       Relevant Documents?
          ↙           ↘
        NO             YES
        ↓               ↓
   Rewrite Query    Generate Answer
        ↓               ↓
     Retrieve         LLM
        ↓               ↓
        └───────────────┘
                ↓
          Final Response
```

This approach makes the application more robust than a basic:

```text
Question → LLM → Answer
```

pipeline.

---

## 🛡️ Hallucination Reduction

A major goal of the system is to reduce unsupported responses.

The chatbot does not simply ask the LLM to answer from its pretrained knowledge.

Instead:

```text
User Question
      ↓
Retrieve Medical Context
      ↓
Check Context Relevance
      ↓
Generate From Retrieved Context
```

The answer-generation prompt explicitly instructs the model to avoid inventing medical information and to state when sufficient information is not available in the knowledge base.

> **Important:** This system is an educational/informational chatbot and should not be treated as a replacement for a qualified medical professional.

---

## 🔬 Why RAG?

A standalone LLM can generate answers using its pretrained knowledge, but this creates problems when the required information is:

* Domain-specific
* Not present in the model's reliable knowledge
* Sensitive to hallucination
* Required to come from a specific knowledge source

RAG addresses this by retrieving relevant information from an external knowledge base and providing that information as context to the LLM.

```text
Traditional LLM

Question → LLM → Answer


RAG

Question
   ↓
Retriever
   ↓
Knowledge Base
   ↓
Relevant Context
   ↓
LLM
   ↓
Grounded Answer
```

---

## 📌 Future Improvements

Potential improvements include:

* [ ] Add source citations to generated answers
* [ ] Add retrieval evaluation metrics
* [ ] Add RAGAS-based evaluation
* [ ] Add conversation memory
* [ ] Add medical safety guardrails
* [ ] Add authentication
* [ ] Add multilingual support
* [ ] Add document upload functionality
* [ ] Add hybrid keyword + semantic retrieval
* [ ] Add reranking for retrieved documents
* [ ] Add Docker deployment
* [ ] Add automated tests
* [ ] Add response confidence indicators

---

## ⚠️ Disclaimer

This project is intended for **educational and informational purposes only**.

It is not a medical diagnostic system and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

Always consult a qualified healthcare professional for medical decisions.

---

## 👨‍💻 Author

**Ankit Kumar**

Computer Science & Engineering

NIT Rourkela

---

## ⭐ Acknowledgements

This project was built using the open-source ecosystem around:

* LangChain
* LangGraph
* Pinecone
* Hugging Face
* Sentence Transformers
* Flask
* OpenRouter

---

## 📄 License


