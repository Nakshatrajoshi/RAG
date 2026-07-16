import os
import streamlit as st
from dotenv import load_dotenv

from main import RAGPipelineWithGroq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(
    page_title="Groq RAG Chatbot",
    page_icon="🚀",
)

st.title("🚀 Groq RAG Chatbot")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found.")
    st.stop()


@st.cache_resource
def load_rag():

    rag = RAGPipelineWithGroq()

    rag.build_pipeline("../data/sample.txt")

    return rag


rag = load_rag()

question = st.text_input("Ask a question")

if question:

    with st.spinner("Thinking..."):

        result = rag.answer(question)

    st.subheader("Answer")

    st.write(result["answer"])

    with st.expander("Retrieved Documents"):

        for i, doc in enumerate(result["context"], 1):
            st.markdown(f"### Document {i}")
            st.write(doc.page_content)