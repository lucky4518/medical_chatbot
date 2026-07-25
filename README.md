# 🩺 Medical Chatbot using RAG, LangChain & Flask

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-Web%20Framework-black)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector%20Database-orange)

An AI-powered **Medical Chatbot** built using **Retrieval-Augmented Generation (RAG)**. The chatbot retrieves relevant information from medical documents stored in a vector database and generates accurate, context-aware responses using a Large Language Model (LLM).

---

# 🚀 Features

- 📚 Retrieval-Augmented Generation (RAG)
- 📄 Medical PDF Knowledge Base
- 🔍 Semantic Search using Embeddings
- 🤖 AI-generated Context-Aware Responses
- ⚡ Fast Retrieval using Pinecone Vector Database
- 🌐 Flask Web Interface
- 💬 Interactive Chat UI
- 🔐 Environment Variable Support
- 📦 Modular Project Structure

---

# 🛠️ Tech Stack

### Backend
- Python
- Flask

### AI / LLM
- LangChain
- OpenAI / OpenRouter
- HuggingFace Embeddings

### Vector Database
- Pinecone

### Frontend
- HTML
- CSS
- JavaScript

### Other Tools
- python-dotenv
- Git
- GitHub

---

# 📂 Project Structure

```text
medical_chatbot/
│
├── app.py
├── requirements.txt
├── setup.py
├── store_index.py
├── template.py
├── .env
│
├── data/
│   └── Medical_book.pdf
│
├── src/
│   ├── helper.py
│   ├── prompt.py
│   └── __init__.py
│
├── static/
│   ├── css/
│   └── js/
│
├── templates/
│   └── chat.html
│
├── research/
│
└── README.md
```

---

# ⚙️ How It Works

1. Medical PDF documents are loaded.
2. Documents are split into smaller chunks.
3. Text embeddings are generated.
4. Embeddings are stored in Pinecone.
5. User submits a medical query.
6. Relevant document chunks are retrieved using semantic search.
7. Retrieved context is passed to the Large Language Model.
8. The chatbot generates a context-aware response.

---

# 🧠 RAG Pipeline

```text
Medical PDF
      │
      ▼
Document Loader
      │
      ▼
Text Splitter
      │
      ▼
Embedding Model
      │
      ▼
Pinecone Vector Database
      │
      ▼
Retriever
      │
      ▼
Large Language Model
      │
      ▼
Generated Response
```

---

# 📥 Installation

## 1. Clone the Repository

```bash
git clone https://github.com/lucky4518/medical_chatbot.git
```

```bash
cd medical_chatbot
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate the environment

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file in the project root.

Example:

```env
PINECONE_API_KEY=YOUR_PINECONE_API_KEY
OPENAI_API_KEY=YOUR_OPENAI_API_KEY
```

If you are using OpenRouter instead of OpenAI:

```env
OPENROUTER_API_KEY=YOUR_OPENROUTER_API_KEY
```

---

# 📚 Build the Vector Database

Run:

```bash
python store_index.py
```

This will:

- Load medical PDF documents
- Split documents into chunks
- Generate embeddings
- Store embeddings in Pinecone

---

# ▶️ Run the Application

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

# 💬 Example Queries

- What are the symptoms of diabetes?
- What causes hypertension?
- Explain asthma.
- What is arthritis?
- What are the symptoms of dengue?
- What is kidney disease?
- Explain pneumonia.
- What are the side effects of insulin?

---

### Sample Response

> Add a screenshot showing chatbot responses.

Example:

```
screenshots/output.png
```
![alt text](image.png)

---

# 📈 Future Improvements

- Voice Input
- Speech-to-Text Support
- Multiple Medical Books
- PDF Upload Support
- Chat History
- Source Citation
- Medical Image Analysis

---

# 📖 Learning Outcomes

Through this project, I gained hands-on experience with:

- Retrieval-Augmented Generation (RAG)
- LangChain Framework
- Prompt Engineering
- Pinecone Vector Database
- Embedding Models
- Semantic Search
- Flask Web Development
- API Integration
- Large Language Models (LLMs)

---

# ⚠️ Disclaimer

This chatbot is intended **only for educational and informational purposes**.

It should **not** be considered a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns.

---

# ⭐ Support

If you found this project helpful, please consider giving it a ⭐ on GitHub.

It motivates me to build more open-source AI projects.

---

# 👨‍💻 Author

**Ankit Kumar**

- GitHub: https://github.com/lucky4518