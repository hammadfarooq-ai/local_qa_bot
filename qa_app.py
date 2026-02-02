import os
import streamlit as st
from datasets import load_dataset
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.chat_models import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables from .env file
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

# Set page config
st.set_page_config(page_title="Local QA Chatbot", layout="wide")

# Title
st.title("Local QA Chatbot")

# Check for OpenAI API key
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("⚠️ OPENAI_API_KEY not found!")
    st.info(f"Looking for .env file at: {env_path.absolute()}")
    if env_path.exists():
        st.warning("⚠️ .env file exists but API key not loaded. Please check the file format.")
        st.code("Expected format: OPENAI_API_KEY=your_key_here")
    else:
        st.warning(f"⚠️ .env file not found at {env_path.absolute()}")
    st.stop()

# Initialize embeddings and LLM
@st.cache_resource
def initialize_embeddings():
    return OpenAIEmbeddings()

@st.cache_resource
def initialize_llm():
    return ChatOpenAI(temperature=0, model="gpt-3.5-turbo")

# Download and preprocess dataset
@st.cache_data
def load_and_preprocess_dataset():
    st.info("Downloading unified_qa dataset (nq_open version)...")
    dataset = load_dataset("unified_qa", "nq_open", split="train")
    
    st.info("Preprocessing data...")
    # Combine question and answer text
    texts = []
    for item in dataset:
        # HuggingFace datasets return items that can be accessed like dictionaries
        try:
            question = item["question"]  # type: ignore
            answer = item["answer"]  # type: ignore
        except (KeyError, TypeError):
            question = getattr(item, "question", "")
            answer = getattr(item, "answer", "")
        # Combine question and answer
        combined_text = f"Question: {question}\nAnswer: {answer}"
        texts.append(combined_text)
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )
    
    chunks = text_splitter.create_documents(texts)
    st.success(f"Created {len(chunks)} text chunks from {len(texts)} Q&A pairs")
    
    return chunks

# Create vector store
@st.cache_resource
def create_vector_store(_chunks, _embeddings):
    st.info("Creating embeddings and FAISS vector store...")
    vector_store = FAISS.from_documents(_chunks, _embeddings)
    st.success("Vector store created successfully!")
    return vector_store

# Initialize QA chain
@st.cache_resource
def create_qa_chain(_vector_store, _llm):
    # Create retriever
    retriever = _vector_store.as_retriever(search_kwargs={"k": 3})
    
    # Create prompt template
    prompt_template = """Use the following pieces of context to answer the question at the end. 
    If you don't know the answer, just say that you don't know, don't try to make up an answer.

    Context:
    {context}

    Question: {question}
    
    Answer:"""
    
    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    # Create QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=_llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    return qa_chain

# Main app logic
def main():
    # Initialize components
    embeddings = initialize_embeddings()
    llm = initialize_llm()
    
    # Load and preprocess dataset
    with st.spinner("Loading dataset..."):
        chunks = load_and_preprocess_dataset()
    
    # Create vector store
    with st.spinner("Creating vector store..."):
        vector_store = create_vector_store(chunks, embeddings)
    
    # Create QA chain
    with st.spinner("Initializing QA chain..."):
        qa_chain = create_qa_chain(vector_store, llm)
    
    st.success("✅ System ready! Ask your questions below.")
    
    # Question input
    question = st.text_input("Enter your question:", placeholder="Ask me anything from the dataset...")
    
    if question:
        with st.spinner("Searching for answer..."):
            try:
                result = qa_chain.invoke({"query": question})
                
                # Display answer
                st.subheader("Answer:")
                st.write(result["result"])
                
                # Display source documents
                with st.expander("View source documents"):
                    for i, doc in enumerate(result.get("source_documents", []), 1):
                        st.write(f"**Source {i}:**")
                        st.write(doc.page_content)
                        st.write("---")
            except Exception as e:
                st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
