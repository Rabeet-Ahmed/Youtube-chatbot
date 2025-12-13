from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate


import os



def getting_transcript(video_id):
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched_transcript = ytt_api.fetch(video_id, languages=['en', 'en-US', 'en-GB'])
        cleaned_texts = [snippet.text.replace("\n", " ").strip() for snippet in fetched_transcript]
        full_transcript = " ".join(cleaned_texts)
        return full_transcript
    except Exception as e:
        print(f"Error fetching transcript: {e}")
        return None
    

def split_transcript(transcript, chunk_size=1000, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = text_splitter.split_text(transcript)
    return chunks

# ----- Constants -----
INDEX_DIR = "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_or_create_vectorstore(video_id):
    index_path = os.path.join(INDEX_DIR, video_id)
    transcript_path = os.path.join(index_path, "transcript.txt")
    
    if os.path.exists(index_path) and os.path.exists(transcript_path):
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    
    # Fetch transcript if index does not exist
    transcript = getting_transcript(video_id)
    if not transcript:
        return None
    
    chunks = split_transcript(transcript)
    vectorstore = embed_chunks_and_save(chunks, video_id)
    return vectorstore


def embed_chunks_and_save(chunks, video_id, embedding_model="sentence-transformers/all-MiniLM-L6-v2"):
    # Initialize embedding model
    hf_embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    
    # Create FAISS vectorstore
    vectorstore = FAISS.from_texts(chunks, embedding=hf_embeddings)
    
    # Create video-specific directory
    index_path = os.path.join(INDEX_DIR, video_id)
    os.makedirs(index_path, exist_ok=True)
    
    # Save FAISS index to video-specific folder
    vectorstore.save_local(index_path)
    
    # Save transcript for reference
    transcript_path = os.path.join(index_path, "transcript.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write("\n".join(chunks))
    
    print(f"FAISS index saved in '{index_path}'")
    return vectorstore

def get_retriever(vectorstore):
    return vectorstore.as_retriever(search_kwargs={"k": 5})

# prompt = ChatPromptTemplate.from_messages = [
#     ("system", """
#      You are a concise, helpful assistant.
#      Use retrieved context to answer the user."""),
#     ("user", """Given the following context:
    
#      {context}
    
#      Answer the question: 
#      {question}

#      """),
# ]

# prompt = RunnableChatPromptTemplate.from_template(prompt)

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text



from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text

def response_chain(retriever):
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
    input_variables = ['context', 'question']
    )

    llm = ChatOllama(model="gemma3:1b", temperature=0)
    main_chain = parallel_chain | prompt | llm | parser
    return main_chain

# print(main_chain.invoke('Is AWS discused in the video? If yes, what is said about it?'))