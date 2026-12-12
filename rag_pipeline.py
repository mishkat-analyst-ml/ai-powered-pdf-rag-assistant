from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

embeddings = OllamaEmbeddings(model="nomic-embed-text")


def create_vectorstore():
    vectorstore = Chroma(
        collection_name="my_documents",
        embedding_function=embeddings,
        persist_directory="chroma_db",
    )

    if vectorstore._collection.count() > 0:
        print("Existing ChromaDB loaded!")
        return vectorstore

    print("Loading PDF documents...")
    docs = DirectoryLoader("data", glob="*.pdf", loader_cls=PyMuPDFLoader).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    print(f"Total chunks: {len(chunks)}")

    for i in range(0, len(chunks), 50):
        vectorstore.add_documents(chunks[i:i + 50])
        print(f"Done {min(i + 50, len(chunks))}/{len(chunks)}")

    print("ChromaDB created successfully!")
    return vectorstore


retriever = create_vectorstore().as_retriever(search_kwargs={"k": 4})