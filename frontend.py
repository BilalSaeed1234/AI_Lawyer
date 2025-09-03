from rag_pipeline import answer_query, retrieve_docs, llm_model
import streamlit as st
import os

# Create directories if they don't exist
if not os.path.exists('pdfs'):
    os.makedirs('pdfs')
if not os.path.exists('vectorstore'):
    os.makedirs('vectorstore')

# Step1: Setup Upload PDF functionality
uploaded_file = st.file_uploader("Upload PDF",
                                 type="pdf",
                                 accept_multiple_files=False)

# Step2: Chatbot Skeleton (Question & Answer)
user_query = st.text_area("Enter your prompt: ", height=150, placeholder="Ask Anything!")
ask_question = st.button("Ask AI Lawyer")

if ask_question:
    if uploaded_file: 
        # Save the uploaded file
        with open(os.path.join('pdfs', uploaded_file.name), "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        st.success(f"PDF {uploaded_file.name} uploaded successfully! Please restart the application to process the new PDF.")
        st.chat_message("user").write(user_query)

        # RAG Pipeline
        retrieved_docs = retrieve_docs(user_query)
        response = answer_query(documents=retrieved_docs, model=llm_model, query=user_query)
        st.chat_message("AI Lawyer").write(response)
    
    else:
        st.error("Kindly upload a valid PDF file first!")