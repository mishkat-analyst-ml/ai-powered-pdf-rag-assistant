import streamlit as st
from rag_pipeline import retriever

st.set_page_config(
    page_title="NEXUS AI | RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "messages" not in st.session_state:
    st.session_state.messages = []




with st.sidebar:

    st.title("🤖 NEXUS AI")
    st.caption("INTELLIGENT RAG ASSISTANT")

    st.divider()

    st.success("System Ready")

    st.markdown("### ⚙️ Workspace")

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown("### 🧠 Technologies")

    st.markdown("""
    - 🔗 LangChain
    - 🗄️ ChromaDB
    - 🦙 Ollama
    - 🐍 Python
    - 🎈 Streamlit
    """)

    st.divider()

    st.markdown("### 📊 Workspace Stats")

    st.metric(
        "Total Messages",
        len(st.session_state.messages)
    )

    st.caption("NEXUS AI • Version 1.0")




st.title("✨ NEXUS AI")

st.subheader("Your Intelligent PDF Knowledge Assistant")

st.write(
    "Ask questions and discover information "
    "from your PDF documents using semantic search."
)

st.divider()



col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.subheader("📚 PDF Documents")
        st.write("Search your document knowledge base.")

with col2:
    with st.container(border=True):
        st.subheader("⚡ Semantic Search")
        st.write("Find relevant information by meaning.")

with col3:
    with st.container(border=True):
        st.subheader("🧠 AI Knowledge")
        st.write("Retrieve context from your documents.")


st.divider()



st.subheader("💬 Conversation")

if not st.session_state.messages:

    with st.container(border=True):
        st.info(
            "Welcome to NEXUS AI! "
            "Ask your first question about your PDF documents below."
        )

else:

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                sources = message.get("sources", [])

                if sources:

                    with st.expander("📂 View Retrieved Sources"):

                        for i, source in enumerate(sources, 1):

                            st.markdown(f"**Document Chunk {i}**")

                            st.write(source["content"])

                            st.caption(
                                f"Source: {source['source']} | "
                                f"Page: {source['page']}"
                            )




question = st.chat_input(
    "💬 Ask anything about your PDF documents..."
)




if question:

    # Display user question

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    

    with st.chat_message("assistant"):

        with st.spinner("🔎 Searching your knowledge base..."):

            try:

                results = retriever.invoke(question)

                sources = []

                for doc in results:

                    sources.append({
                        "content": doc.page_content,
                        "source": doc.metadata.get(
                            "source", "Unknown"
                        ),
                        "page": doc.metadata.get(
                            "page", "Unknown"
                        )
                    })

                if results:

                    response = (
                        f"✅ **Search completed successfully!**\n\n"
                        f"Found **{len(results)} relevant document "
                        f"chunks** for your question."
                    )

                    st.success("Relevant information found!")

                    st.markdown(response)

                    with st.expander("📂 Explore Retrieved Documents"):

                        for i, source in enumerate(sources, 1):

                            st.markdown(f"**Document Chunk {i}**")

                            st.write(source["content"])

                            st.caption(
                                f"Source: {source['source']} | "
                                f"Page: {source['page']}"
                            )

                else:

                    response = (
                        "I couldn't find relevant information "
                        "in your PDF documents."
                    )

                    st.warning(response)

                # Save assistant response

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "sources": sources
                })

            except Exception as e:

                response = f"Something went wrong: {e}"

                st.error(response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "sources": []
                })




st.divider()

st.caption(
    "🤖 NEXUS AI | Powered by LangChain, ChromaDB and Ollama"
)

st.caption(
    "Your Documents • Your Knowledge • Your AI Workspace"
)
