from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup Embeddings Model (Use Gemini Embeddings)
def get_embedding_model():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment variables")
    
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key
    )
    return embeddings

# Load PDF and create chunks only if the file exists
pdfs_directory = 'pdfs/'
file_path = os.path.join(pdfs_directory, 'universal_declaration_of_human_rights.pdf')

# Convert to absolute path for better reliability
absolute_file_path = os.path.abspath(file_path)

# Check if the file exists before trying to load it
if os.path.exists(absolute_file_path):
    def load_pdf(file_path):
        loader = PDFPlumberLoader(file_path)
        documents = loader.load()
        return documents

    documents = load_pdf(absolute_file_path)

    def create_chunks(documents): 
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True
        )
        text_chunks = text_splitter.split_documents(documents)
        return text_chunks

    text_chunks = create_chunks(documents)
    
    # Load FAISS database if it exists, otherwise create it
    FAISS_DB_PATH = "vectorstore/db_faiss"
    
    if os.path.exists(FAISS_DB_PATH):
        # Load existing database
        faiss_db = FAISS.load_local(FAISS_DB_PATH, get_embedding_model(), allow_dangerous_deserialization=True)
    else:
        # Create new database
        faiss_db = FAISS.from_documents(text_chunks, get_embedding_model())
        faiss_db.save_local(FAISS_DB_PATH)
else:
    # Create empty variables if file doesn't exist
    documents = []
    text_chunks = []
    faiss_db = None
    print(f"Warning: File {absolute_file_path} not found. Please upload a PDF first.")