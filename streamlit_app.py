
import streamlit as st
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from rag_pipeline import retriever, pdf_ready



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



if "messages" not in st.session_state:
    st.session_state.messages = []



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

    st.subheader("💾 Conversation")

    history = ""

    for message in st.session_state.messages:
        history += (
            f"\n{message['role'].upper()}:\n"
            f"{message['content']}\n"
        )

    st.download_button(
        "Save History",
        data=history if history else "No conversation yet.",
        file_name="nexus_chat_history.txt",
        mime="text/plain",
        use_container_width=True
    )

    st.divider()

    st.subheader("🧠 Technologies")

    st.write("""
    - Streamlit
    - LangChain
    - Groq AI
    - FastEmbed
    - ChromaDB
    - PyMuPDF
    """)

    st.divider()

    st.metric(
        "Total Messages",
        len(st.session_state.messages)
    )



st.title("✨ NEXUS AI")

st.subheader("Your Intelligent PDF Assistant")

st.write(
    "Upload your knowledge into PDFs and ask questions. "
    "NEXUS AI finds relevant information and generates "
    "clear, intelligent answers."
)

st.divider()



col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.subheader("📚 PDF Documents")
        st.write("Search your personal PDF knowledge base.")

with col2:
    with st.container(border=True):
        st.subheader("⚡ Smart Search")
        st.write("Find relevant information using local embeddings.")

with col3:
    with st.container(border=True):
        st.subheader("🤖 AI Answers")
        st.write("Get clear answers powered by Groq AI.")


st.divider()



st.subheader("📄 Knowledge Base")

if pdf_ready:
    st.success("Your PDF knowledge base is ready!")
else:
    st.warning(
        "No PDF documents found. Add PDF files to the data folder "
        "and restart the app."
    )


st.divider()



st.subheader("💬 Chat with NEXUS AI")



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



question = st.chat_input(
    "Ask anything about your PDF documents..."
)


if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)


    
    with st.chat_message("assistant"):

        try:

            if not API_KEY:
                raise ValueError(
                    "Groq API key is missing. "
                    "Add GROQ_API_KEY to Streamlit Cloud Secrets."
                )

            if not pdf_ready:
                raise ValueError(
                    "No PDF documents are available. "
                    "Please add PDFs to the data folder."
                )

            llm = ChatGroq(
                model="openai/gpt-oss-20b",
                temperature=0,
                groq_api_key=API_KEY
            )

            with st.spinner("NEXUS AI is thinking..."):

                # Search relevant PDF content
                results = retriever.invoke(question)

                if results:

                    context = "\n\n".join(
                        doc.page_content for doc in results
                    )

                    prompt = f"""
You are NEXUS AI, an intelligent PDF assistant.

Instructions:
- Answer clearly and simply.
- Use the supplied PDF information.
- Explain the answer naturally.
- Do not list document chunks.
- Do not invent facts.
- If the answer is not in the PDFs, say so clearly.

PDF INFORMATION:
{context}

USER QUESTION:
{question}

ANSWER:
"""

                    response = llm.invoke(prompt)

                    answer = response.content

                    source = {
                        "content": results[0].page_content,
                        "name": os.path.basename(
                            results[0].metadata.get(
                                "source", "Unknown"
                            )
                        ),
                        "page": results[0].metadata.get(
                            "page", 0
                        ) + 1
                    }

                else:

                    answer = (
                        "Sorry, I couldn't find relevant "
                        "information in your PDFs."
                    )

                    source = None


            # Display answer
            st.markdown(answer)


            # Display source
            if source:

                with st.expander("📄 View Source Document"):

                    st.write(source["content"])

                    st.caption(
                        f"Document: {source['name']} | "
                        f"Page: {source['page']}"
                    )


            # Save assistant message
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "source": source
            })


        except Exception as e:

            error_message = f"Sorry, something went wrong: {e}"

            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
                "source": None
            })


# Footer
st.divider()

st.caption(
    "🤖 NEXUS AI | Your Documents • Your Knowledge • Your AI"
)
