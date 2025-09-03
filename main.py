import streamlit as st
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.error("Gemini API key not found. Please check your .env file.")
    st.stop()

genai.configure(api_key=GEMINI_API_KEY)

custom_prompt_template = """
Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer. 
Dont provide anything out of the given context
Question: {question} 
Context: {context} 
Answer:
"""

# Setup paths and models
FAISS_DB_PATH = "vectorstore/db_faiss"
pdfs_directory = 'pdfs/'

# Initialize Gemini model
llm_model = genai.GenerativeModel('gemini-2.5-flash')

def get_embedding_model():
    return GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=GEMINI_API_KEY
    )

def load_pdf(file_path):
    loader = PDFPlumberLoader(file_path)
    return loader.load()

def create_chunks(documents): 
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 2000,
        chunk_overlap = 200,
        add_start_index = True
    )
    return text_splitter.split_documents(documents)

# ✅ Only build once, else always load from disk
def get_vector_store(file_path, db_path):
    if os.path.exists(db_path):
        return FAISS.load_local(
            db_path,
            get_embedding_model(),
            allow_dangerous_deserialization=True
        )
    else:
        documents = load_pdf(file_path)
        text_chunks = create_chunks(documents)
        faiss_db = FAISS.from_documents(text_chunks, get_embedding_model())
        faiss_db.save_local(db_path)
        return faiss_db

def retrieve_docs(faiss_db, query):
    return faiss_db.similarity_search(query)

def get_context(documents):
    return "\n\n".join([doc.page_content for doc in documents])

def answer_query(documents, model, query):
    context = get_context(documents)
    prompt = custom_prompt_template.format(question=query, context=context)
    response = model.generate_content(prompt)
    return response.text

# Streamlit UI
uploaded_file = st.file_uploader("Upload PDF", type="pdf", accept_multiple_files=False)

user_query = st.text_area("Enter your prompt: ", height=150, placeholder="Ask Anything!")
ask_question = st.button("Ask AI Lawyer")

if ask_question:
    if uploaded_file and user_query:
        with st.spinner("Processing your document and generating response..."):
            try:
                # Save uploaded file
                pdf_path = os.path.join(pdfs_directory, uploaded_file.name)
                if not os.path.exists(pdfs_directory):
                    os.makedirs(pdfs_directory)
                with open(pdf_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # ✅ Build or load FAISS index
                faiss_db = get_vector_store(pdf_path, FAISS_DB_PATH)

                # Search + Answer
                retrieved_docs = retrieve_docs(faiss_db, user_query)
                response = answer_query(retrieved_docs, llm_model, user_query)

                st.chat_message("user").write(user_query)
                st.chat_message("AI Lawyer").write(response)

            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
    else:
        st.error("Kindly upload a valid PDF file and/or ask a valid Question!")
