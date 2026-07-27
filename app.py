import os
import tempfile
# pyrefly: ignore [missing-import]
import streamlit as st
from dotenv import load_dotenv

# Document Loaders & Splitters
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings, Vector Store, & LLM
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_chroma import Chroma

# Prompt & Chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load environment variables (.env file with MISTRAL_API_KEY)
load_dotenv()

# Page Setup
st.set_page_config(page_title="PDF RAG Assistant", page_icon="📚", layout="wide")
st.title("📚 Chat with your PDF (Mistral RAG)")

# -----------------------------------------------------------------------------
# Function to Process PDF and Build RAG Chain
# Using @st.cache_resource so it runs ONLY when a new PDF is uploaded
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def process_pdf_and_build_chain(file_bytes, file_name):
    # Create a temporary file to save the uploaded PDF bytes
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        # 1. Load PDF
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        # 2. Split Document into Chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)

        # 3. Embeddings & Chroma Vector Store
        embeddings = MistralAIEmbeddings(model="mistral-embed")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        # 4. Retriever & LLM Setup
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        llm = ChatMistralAI(model="mistral-large-latest", temperature=0)

        # 5. Prompt Template
        template = """You are a helpful assistant answering questions based on the provided document.
Answer the question using ONLY the context provided below. If you do not know the answer based on the context, say "I cannot find the answer in the provided document."

Context:
{context}

Question: 
{question}

Answer:"""
        prompt = ChatPromptTemplate.from_template(template)

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        # 6. Build LCEL Chain
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        return rag_chain, len(documents), len(chunks)

    finally:
        # Clean up temporary file after processing
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# -----------------------------------------------------------------------------
# Sidebar: PDF File Upload
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("📄 Document Upload")
    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

    if uploaded_file:
        st.success(f"Uploaded: **{uploaded_file.name}**")
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

# -----------------------------------------------------------------------------
# Main Chat Interface
# -----------------------------------------------------------------------------
# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display existing chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Main Application Logic
if uploaded_file is None:
    st.info("👈 Please upload a PDF file in the sidebar to get started!")
else:
    # Process PDF and build chain (cached)
    with st.spinner("Processing PDF and building vector index..."):
        file_bytes = uploaded_file.getvalue()
        rag_chain, page_count, chunk_count = process_pdf_and_build_chain(file_bytes, uploaded_file.name)

    # Show PDF stats in sidebar
    with st.sidebar:
        st.metric("Total Pages", page_count)
        st.metric("Text Chunks", chunk_count)

    # Accept user question
    if user_question := st.chat_input("Ask a question about your PDF..."):
        # Display user message in chat
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Searching document & generating answer..."):
                response = rag_chain.invoke(user_question)
                st.markdown(response)

        # Save assistant message to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})
