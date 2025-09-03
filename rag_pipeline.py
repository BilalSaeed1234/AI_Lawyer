import google.generativeai as genai
from vector_database import faiss_db
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("Gemini API key not found. Please check your .env file.")

genai.configure(api_key=GEMINI_API_KEY)

# Setup LLM (Use Gemini 2.5 Flash)
llm_model = genai.GenerativeModel('gemini-2.5-flash')

# Retrieve Docs
def retrieve_docs(query):
    if faiss_db is None:
        return []
    return faiss_db.similarity_search(query)

def get_context(documents):
    if not documents:
        return "No documents available. Please upload a PDF file first."
    context = "\n\n".join([doc.page_content for doc in documents])
    return context

# Answer Question
custom_prompt_template = """
Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer. 
Dont provide anything out of the given context
Question: {question} 
Context: {context} 
Answer:
"""

def answer_query(documents, model, query):
    if not documents:
        return "Please upload a PDF file first to create a knowledge base."
    
    context = get_context(documents)
    
    # Format the prompt according to the template
    prompt = custom_prompt_template.format(question=query, context=context)
    
    # Generate response using Gemini
    response = model.generate_content(prompt)
    
    return response.text