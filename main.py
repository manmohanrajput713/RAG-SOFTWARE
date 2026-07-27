import os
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

# 1. Load Environment Variables
load_dotenv()


def build_rag_system(pdf_path: str):
    print("--- Step 1: Loading PDF ---")
    # PyPDFLoader reads the PDF and splits it page by page
    loader = PyPDFLoader(pdf_path)
    raw_documents = loader.load()
    print(f"Loaded {len(raw_documents)} pages.")

    print("\n--- Step 2: Splitting Text into Chunks ---")
    # We break text into smaller chunks so the embedding model stays precise
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,      # Number of characters per chunk
        chunk_overlap=200     # Overlap prevents cutting off context between chunks
    )
    chunks = text_splitter.split_documents(raw_documents)
    print(f"Created {len(chunks)} text chunks.")

    print("\n--- Step 3: Generating Embeddings & Storing in Vector DB ---")
    # Initialize Mistral's embedding model
    embeddings = MistralAIEmbeddings(model="mistral-embed")

    # Chroma embeds each chunk automatically and creates an in-memory vector database
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"  # Saves DB locally so you don't re-embed every run
    )
    print("Vector database built successfully!")

    print("\n--- Step 4: Converting Vector Store into a Retriever ---")
    # Search for the top 3 most similar text chunks for any question
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    print("\n--- Step 5: Setting Up the LLM & Prompt Template ---")
    llm = ChatMistralAI(model="mistral-large-latest", temperature=0)

    # Define how the context and question should be passed to the model
    template = """You are a helpful assistant answering questions based on the provided document.
Answer the question using ONLY the context provided below. If you do not know the answer based on the context, say "I cannot find the answer in the provided document."

Context:
{context}

Question: 
{question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)

    # Utility function to combine retrieved document chunks into a single string
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Build the LCEL (LangChain Expression Language) Chain
    # 1. Retrieve relevant docs & pass user question
    # 2. Format context into the prompt
    # 3. Pass prompt to Mistral LLM
    # 4. Parse the output string
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# --- Main Execution Loop ---
if __name__ == "__main__":
    pdf_file_path = "Transformers.pdf"  # Replace with your PDF filename

    if not os.path.exists(pdf_file_path):
        print(f"Error: Could not find '{pdf_file_path}'. Please place a PDF in this directory.")
    else:
        # Build the system once
        rag_chain = build_rag_system(pdf_file_path)

        # Interactive Q&A loop
        print("\n" + "="*50)
        print("RAG System Ready! Ask a question about your PDF (type 'exit' to quit):")
        print("="*50)

        while True:
            user_query = input("\nYour Question: ")
            if user_query.lower() in ["exit", "quit"]:
                break
            
            if user_query.strip() == "":
                continue

            print("\nSearching document and generating answer...")
            response = rag_chain.invoke(user_query)
            print(f"\nResponse:\n{response}")