# 🤖 NEXUS AI — AI-Powered PDF RAG Assistant

### Intelligent Document Retrieval Using LangChain, ChromaDB, Ollama & Streamlit

I built **NEXUS AI**, an AI-powered PDF document retrieval assistant that allows users to search and discover relevant information from multiple PDF documents using semantic search.

My goal with this project was to understand and implement the core concepts of **Retrieval-Augmented Generation (RAG)**, including document ingestion, text preprocessing, chunking, embeddings, vector databases, and semantic retrieval.

Instead of manually searching through hundreds of pages, users can enter a question through my Streamlit interface and retrieve relevant document passages with their source filenames and page numbers.

---

## 🚀 Key Features

- **Multiple PDF Ingestion:** Load multiple PDF documents from a dedicated data directory.
- **PDF Text Extraction:** Extract text from PDF files using PyMuPDFLoader.
- **Text Cleaning:** Handle invalid Unicode characters during document preprocessing.
- **Recursive Text Chunking:** Split large documents into smaller chunks while maintaining contextual overlap.
- **Vector Embeddings:** Generate document embeddings using the Nomic Embed Text model through Ollama.
- **Vector Database:** Store document embeddings in ChromaDB.
- **Semantic Search:** Retrieve relevant document chunks based on the meaning of user queries.
- **Source Tracking:** Display original document filenames and page numbers.
- **Interactive Interface:** Build a user-friendly Streamlit application.
- **Conversation History:** Maintain user questions and retrieved results during the active session.

---

## 🛠️ Technologies I Used

| Technology | How I Used It |
|---|---|
| Python | Core development |
| LangChain | Document processing and retrieval |
| PyMuPDFLoader | Extracting PDF content |
| RecursiveCharacterTextSplitter | Splitting documents into chunks |
| Ollama | Running local embedding models |
| Nomic Embed Text | Generating vector embeddings |
| ChromaDB | Storing and retrieving document vectors |
| Streamlit | Building the interactive frontend |

---

## 🧠 How My RAG Pipeline Works

I implemented the following document ingestion and retrieval workflow:

1. **Document Loading:** I load multiple PDF files from my `data/` directory using DirectoryLoader and PyMuPDFLoader.

2. **Text Cleaning:** I clean invalid Unicode characters extracted from PDF documents.

3. **Text Splitting:** I use RecursiveCharacterTextSplitter with a chunk size of 1000 characters and an overlap of 200 characters.

4. **Embedding Generation:** I convert document chunks into vector embeddings using Nomic Embed Text.

5. **Vector Storage:** I store the generated embeddings in a ChromaDB vector database.

6. **Semantic Retrieval:** I configure a retriever to find the top 4 relevant document chunks for a user's query.

7. **Frontend Integration:** I connect the retrieval pipeline to my Streamlit application.

8. **Source Display:** I display retrieved document content along with its filename and page number.

---

## 📚 PDF Knowledge Base

I included the following technical books in my `data/` directory to build and test my document retrieval system:

1. **Building LLMs From Scratch**
2. **Designing Machine Learning Systems**
3. **Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow**
4. **Python Crash Course**

These documents provide technical material related to Python programming, machine learning systems, and large language models.

My application uses these PDFs as its document knowledge base for semantic retrieval.

---

## ⚙️ Configuration

I configured my document processing pipeline with the following parameters:

| Parameter | Configuration |
|---|---|
| PDF Loader | PyMuPDFLoader |
| Chunk Size | 1000 |
| Chunk Overlap | 200 |
| Embedding Model | nomic-embed-text |
| Vector Database | ChromaDB |
| Collection Name | my_documents |
| Retrieval Count | Top 4 |
| Database Storage | chroma_db |

---

## 💻 Installation and Setup

Follow these steps to run my project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/mishkat-analyst-ml/ai-powered-pdf-rag-assistant.git
```

### 2. Navigate to the Project

```bash
cd ai-powered-pdf-rag-assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Install Ollama

Download Ollama:

https://ollama.com/download

Pull the embedding model:

```bash
ollama pull nomic-embed-text
```

Make sure the Ollama service is running.

### 6. Run the Application

```bash
streamlit run streamlit_app.py
```

Open the local Streamlit URL in your browser.

---

## 🎯 What I Learned

While developing this project, I gained practical experience with:

- Understanding the fundamentals of Retrieval-Augmented Generation.
- Building a document ingestion pipeline.
- Extracting and preprocessing PDF documents.
- Applying recursive text splitting techniques.
- Generating vector embeddings.
- Working with vector databases.
- Implementing semantic similarity search.
- Connecting backend retrieval logic with a Streamlit frontend.
- Displaying document sources for retrieval transparency.

---

## 🔮 Future Improvements

I plan to extend this project with:

- Integrating an LLM to generate contextual answers from retrieved documents.
- Implementing prompt engineering and context-aware question answering.
- Adding conversational memory.
- Improving retrieval accuracy using reranking.
- Supporting additional document formats.
- Evaluating retrieval and answer quality using RAGAS.
- Adding document upload functionality.
- Deploying a cloud-compatible version.

---

## 👨‍💻 About Me

**Mishkat Ullah**

AI Engineer | Generative AI | Large Language Models | RAG Applications

I enjoy building practical AI applications and exploring how modern LLM technologies can solve real-world problems.



---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback.

**NEXUS AI — Your Documents. Your Knowledge. Your AI Workspace.**



