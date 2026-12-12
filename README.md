# 🤖 NEXUS AI – Intelligent PDF RAG Assistant

### Your Documents • Your Knowledge • Your AI

I built **NEXUS AI**, an AI-powered PDF Question Answering Assistant that allows users to ask questions about their PDF documents and receive clear, intelligent, AI-generated answers.

I developed this project using Python, Streamlit, LangChain, ChromaDB, FastEmbed, and Groq API.

My goal was to build a simple, fast, and user-friendly AI assistant that can understand PDF content, retrieve relevant information, and generate meaningful answers using an LLM.

---

## 🚀 Project Overview

NEXUS AI uses Retrieval-Augmented Generation (RAG) to answer questions based on information stored in PDF documents.

Instead of manually searching through lengthy PDF files, users can simply ask questions and receive answers based on the relevant document content.

The project combines local embeddings and vector search with a cloud-hosted language model.

---

## ✨ Key Features

- 📚 **PDF Document Loading:** Load PDF documents using PyMuPDF.
- ⚡ **Fast Local Embeddings:** Generate embeddings using FastEmbed without requiring an embedding API key.
- 🗄️ **Vector Database:** Store document embeddings in ChromaDB.
- 🔍 **Semantic Search:** Retrieve relevant document content based on user questions.
- 🤖 **AI-Powered Answers:** Generate natural-language answers using Groq API.
- 💬 **Interactive Chatbot:** Ask questions through a simple Streamlit interface.
- 📄 **Source Documents:** View the best-matching retrieved document passage.
- 💾 **Save Chat History:** Download conversations as a text file.
- 🗑️ **Chat Management:** Start a new chat or clear the current conversation.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface |
| LangChain | RAG application framework |
| FastEmbed | Local text embeddings |
