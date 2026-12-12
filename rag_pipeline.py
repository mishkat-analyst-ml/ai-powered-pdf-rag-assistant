
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


embeddings = FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

vectorstore = Chroma(
    collection_name="nexus_documents",
    embedding_function=embeddings,
    persist_directory="chroma_db"
)


if vectorstore._collection.count() == 0:

    data_folder = Path("data")

    if data_folder.exists():

        docs = DirectoryLoader(
            str(data_folder),
            glob="*.pdf",
            loader_cls=PyMuPDFLoader,
            silent_errors=True
        ).load()

        if docs:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=900,
                chunk_overlap=150
            )

            chunks = splitter.split_documents(docs)

            if chunks:
                vectorstore.add_documents(chunks)


pdf_ready = vectorstore._collection.count() > 0

# Retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)
