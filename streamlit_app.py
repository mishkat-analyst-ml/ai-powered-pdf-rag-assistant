
import streamlit as st
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from rag_pipeline import retriever


load_dotenv()

st.set_page_config(
    page_title="NEXUS AI",
    page_icon="🤖",
    layout="wide"
)

API_KEY = os.getenv("GROQ_API_KEY")

try:
    API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    pass


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:

    st.title("🤖 NEXUS AI")
    st.caption("PDF KNOWLEDGE ASSISTANT")

    st.divider()

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # Save conversation
    history = ""

    for message in st.session_state.messages:
        history += (
            f"\n{message['role'].upper()}:\n"
            f"{message['content']}\n"
        )

    st.download_button(
        "💾 Save History",
        history,
        file_name="nexus_chat_history.txt",
        use_container_width=True
    )

    st.divider()

    st.subheader("🧠 Technologies")

    st.write("""
    - Streamlit
    - LangChain
    - Groq API
    - FastEmbed
    - ChromaDB
    - PyMuPDF
    """)

    st.divider()

    st.metric(
        "Total Messages",
        len(st.session_state.messages)
    )


# Main page
st.title("✨ NEXUS AI")

st.subheader("Your Intelligent PDF Assistant")

st.write(
    "Ask questions about your PDF documents "
    "and receive intelligent answers."
)

st.divider()


# Features
col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.subheader("📚 PDF Documents")
        st.write("Your personal knowledge base.")

with col2:
    with st.container(border=True):
        st.subheader("⚡ Fast Search")
        st.write("Find relevant information.")

with col3:
    with st.container(border=True):
        st.subheader("🤖 AI Answers")
        st.write("Get clear explanations.")


st.divider()

st.subheader("💬 Conversation")


# Show previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("source"):

            with st.expander("📄 View Source Document"):

                st.write(message["source"]["content"])

                st.caption(
                    f"Document: {message['source']['name']} | "
                    f"Page: {message['source']['page']}"
                )


# Ask question
question = st.chat_input("Ask anything about your PDFs...")


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        try:

            if not API_KEY:
                raise ValueError("Groq API key is missing.")

            llm = ChatGroq(
                model="openai/gpt-oss-20b",
                temperature=0,
                groq_api_key=API_KEY
            )

            with st.spinner("Thinking..."):

                # Search PDF documents
                results = retriever.invoke(question)

                if results:

                    context = "\n\n".join(
                        doc.page_content for doc in results
                    )

                    prompt = f"""
You are NEXUS AI, a helpful PDF assistant.

Answer the question clearly and simply.

Use the PDF information below.
Explain the topic naturally.
Do not list document chunks.
Do not invent information.

If the answer is not in the PDFs,
say that clearly.

PDF INFORMATION:
{context}

QUESTION:
{question}

ANSWER:
"""

                    answer = llm.invoke(prompt).content

                    source = {
                        "content": results[0].page_content,
                        "name": os.path.basename(
                            results[0].metadata.get("source", "Unknown")
                        ),
                        "page": results[0].metadata.get("page", 0) + 1
                    }

                else:

                    answer = "Sorry, I couldn't find relevant information in your PDFs."
                    source = None

            st.markdown(answer)

            if source:

                with st.expander("📄 View Source Document"):

                    st.write(source["content"])

                    st.caption(
                        f"Document: {source['name']} | "
                        f"Page: {source['page']}"
                    )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "source": source
            })

        except Exception as e:

            st.error(f"Something went wrong: {e}")


st.divider()

st.caption("🤖 NEXUS AI | Your Documents • Your Knowledge • Your AI")
