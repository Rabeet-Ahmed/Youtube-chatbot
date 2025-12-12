from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
import streamlit as st
import os







# ----- Constants -----
INDEX_DIR = "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ----- Functions -----
def getting_transcript(video_id):
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched_transcript = ytt_api.fetch(video_id, languages=['en', 'en-US', 'en-GB'])
        cleaned_texts = [snippet.text.replace("\n", " ").strip() for snippet in fetched_transcript]
        full_transcript = " ".join(cleaned_texts)
        return full_transcript
    except Exception as e:
        st.error(f"Error fetching transcript: {e}")
        return None

def split_transcript(transcript, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(transcript)

def embed_chunks_and_save(chunks, index_dir=INDEX_DIR):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_texts(chunks, embeddings)
    os.makedirs(index_dir, exist_ok=True)
    vectorstore.save_local(index_dir)
    return vectorstore

def load_or_create_vectorstore(video_id):
    index_path = os.path.join(INDEX_DIR, video_id)
    transcript_path = os.path.join(index_path, "transcript.txt")
    
    if os.path.exists(index_path) and os.path.exists(transcript_path):
        st.info("Loading existing vectorstore...")
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    
    # Fetch transcript if index does not exist
    transcript = getting_transcript(video_id)
    if not transcript:
        return None
    
    chunks = split_transcript(transcript)
    
    # Save transcript locally
    os.makedirs(index_path, exist_ok=True)
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript)
    
    st.info("Creating new vectorstore...")
    return embed_chunks_and_save(chunks, index_path)

def get_retriever(vectorstore):
    return vectorstore.as_retriever(search_kwargs={"k": 5})

def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)

# ----- Streamlit UI -----
st.title("YouTube Video Q&A Chatbot")

video_id = st.text_input("Enter YouTube Video ID:")

if video_id:
    vectorstore = load_or_create_vectorstore(video_id)
    if vectorstore:
        retriever = get_retriever(vectorstore)
        
        question = st.text_input("Ask a question about the video:")
        
        if question:
            # Prepare parallel chain
            parallel_chain = RunnableParallel({
                'context': retriever | RunnableLambda(format_docs),
                'question': RunnablePassthrough()
            })
            parser = StrOutputParser()
            
            prompt = PromptTemplate(
                template="""
                You are a helpful assistant.
                Answer ONLY from the provided transcript context.
                If the context is insufficient, just say you don't know.

                {context}
                Question: {question}
                """,
                input_variables=['context', 'question']
            )
            
            llm = ChatOllama(model="gemma3:1b", temperature=0)
            main_chain = parallel_chain | prompt | llm | parser
            
            answer = main_chain.invoke(question)
            st.markdown(f"**Answer:** {answer}")