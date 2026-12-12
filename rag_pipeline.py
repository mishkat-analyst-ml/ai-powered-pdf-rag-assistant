
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Fast local embeddings (No API required)
embeddings = FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

# Load ChromaDB
vectorstore = Chroma(
    collection_name="nexus_documents",
    embedding_function=embeddings,
    persist_directory="chroma_db"
)

# Load PDFs only when database is empty
if vectorstore._collection.count() == 0:

    docs = DirectoryLoader(
        "data",
        glob="*.pdf",
        loader_cls=PyMuPDFLoader
    ).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(docs)

    if chunks:
        vectorstore.add_documents(chunks)

# Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)
