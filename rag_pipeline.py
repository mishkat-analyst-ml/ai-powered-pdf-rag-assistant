
from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyMuPDFLoader
)
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter




BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "nexus_documents"




embeddings = FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    batch_size=1,
    parallel=1,
    threads=1,
    max_length=256
)




vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR)
)




def index_pdfs():

    try:

        existing_count = vectorstore._collection.count()

       
        if existing_count > 0:
            print(f"Existing documents found: {existing_count}")
            return True

        
        if not DATA_DIR.exists():
            print("Data folder does not exist.")
            return False

     
        pdf_files = list(DATA_DIR.glob("*.pdf"))

        if not pdf_files:
            print("No PDF files found.")
            return False

        print(f"Found {len(pdf_files)} PDF files.")

      
        all_chunks = []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=80
        )

        for pdf_file in pdf_files:

            try:

                print(f"Processing: {pdf_file.name}")

                loader = PyMuPDFLoader(str(pdf_file))

                documents = loader.load()

                if not documents:
                    continue

                chunks = splitter.split_documents(documents)

                all_chunks.extend(chunks)

            except Exception as error:

                print(f"PDF processing error: {error}")
                continue

        if not all_chunks:
            print("No readable PDF content found.")
            return False

        # Add documents in small batches
        BATCH_SIZE = 4

        total_chunks = len(all_chunks)

        print(f"Total chunks: {total_chunks}")

        for i in range(0, total_chunks, BATCH_SIZE):

            batch = all_chunks[i:i + BATCH_SIZE]

            vectorstore.add_documents(batch)

            print(
                f"Indexed {min(i + BATCH_SIZE, total_chunks)}"
                f"/{total_chunks} chunks"
            )

        print("PDF indexing completed successfully.")

        return True

    except Exception as error:

        print(f"RAG indexing error: {error}")

        return False




pdf_ready = index_pdfs()




retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 3
    }
)
