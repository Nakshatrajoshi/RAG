from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
)


class RAGPipelineWithGroq:

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

        self.llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name=GROQ_MODEL,
            temperature=0.3,
        )

        self.vector_store = None
        self.chain = None

    def load_documents(self, file_path):
        loader = TextLoader(file_path)
        return loader.load()

    def create_chunks(self, documents):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        return splitter.split_documents(documents)

    def build_vector_store(self, chunks):
        self.vector_store = FAISS.from_documents(
            chunks,
            self.embeddings,
        )

    def create_chain(self):

        prompt = ChatPromptTemplate.from_template(
            """
You are a helpful assistant.

Use ONLY the context below.

Context:
{context}

Question:
{question}

Answer:
"""
        )

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        retriever = self.vector_store.as_retriever()

        self.chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough(),
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def build_pipeline(self, file_path):

        docs = self.load_documents(file_path)

        chunks = self.create_chunks(docs)

        self.build_vector_store(chunks)

        self.create_chain()

    def answer(self, question):

        docs = self.vector_store.similarity_search(question, k=3)

        answer = self.chain.invoke(question)

        return {
            "answer": answer,
            "context": docs,
        }