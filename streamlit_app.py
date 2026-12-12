
import os
import streamlit as st

from groq import Groq
from dotenv import load_dotenv

from rag_pipeline import (
    extract_pdf_text,
    split_text,
    retrieve_relevant_chunks
)


load_dotenv()

st.set_page_config(
    page_title="NEXUS AI",
    page_icon="📚",
    layout="centered"
)


# Get Groq API key
try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# Application title
st.title("📚 NEXUS AI")
st.caption("Your AI-powered PDF assistant")


# Check API key
if not GROQ_API_KEY:
    st.error("Groq API key is missing. Configure GROQ_API_KEY in Secrets.")
    st.stop()


# Create Groq client
client = Groq(api_key=GROQ_API_KEY)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


# Sidebar
with st.sidebar:

    st.header("NEXUS AI")

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.subheader("Upload your PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"]
    )

    if uploaded_file is not None:

        fingerprint = (
            uploaded_file.name,
            uploaded_file.size
        )

        if st.session_state.pdf_name != fingerprint:

            with st.spinner("Reading and processing PDF..."):

                try:
                    pdf_text = extract_pdf_text(
                        uploaded_file.getvalue()
                    )

                    chunks = split_text(pdf_text)

                    if not chunks:
                        st.error("No readable text found in this PDF.")

                    else:
                        st.session_state.chunks = chunks
                        st.session_state.pdf_name = fingerprint
                        st.session_state.messages = []

                        st.success("PDF processed successfully!")

                except Exception as error:
                    st.error(f"PDF processing failed: {error}")

    if st.session_state.pdf_name:
        st.success("PDF ready for questions")

        st.caption(
            f"Document: {st.session_state.pdf_name[0]}"
        )

    else:
        st.info("Upload a PDF to begin.")


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
question = st.chat_input("Ask a question about your PDF...")


if question:

    if not st.session_state.chunks:
        st.warning("Please upload a PDF first.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    relevant_chunks = retrieve_relevant_chunks(
                        question,
                        st.session_state.chunks,
                        top_k=4
                    )

                    if not relevant_chunks:

                        answer = (
                            "I couldn't find relevant information "
                            "in the uploaded PDF."
                        )

                    else:

                        context = "\n\n".join(relevant_chunks)

                        response = client.chat.completions.create(
                            model="openai/gpt-oss-20b",
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are NEXUS AI, a helpful PDF "
                                        "assistant. Answer using only the "
                                        "provided PDF context. If the answer "
                                        "is not in the context, clearly say "
                                        "that the PDF does not contain the "
                                        "answer. Give clear, concise answers."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        f"PDF CONTEXT:\n{context}\n\n"
                                        f"QUESTION:\n{question}"
                                    )
                                }
                            ],
                            temperature=0.2,
                            max_tokens=700
                        )

                        answer = response.choices[0].message.content

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:

                    st.error(
                        f"Something went wrong. Please try again. "
                        f"Details: {error}"
                    )
