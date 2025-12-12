import streamlit as st
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tempfile
import requests
import os



from langchain_core.documents import Document

def merge_small_docs(docs, min_length=100):
    merged = []
    buffer = ""
    buffer_meta = {}

    for doc in docs:
        text = doc.page_content.strip()

        if len(text) < min_length:
            buffer += " " + text
            buffer_meta = doc.metadata
        else:
            if buffer:
                merged.append(Document(page_content=buffer.strip(), metadata=buffer_meta))
                buffer = ""
            merged.append(Document(page_content=text, metadata=doc.metadata))

    if buffer:
        merged.append(Document(page_content=buffer.strip(), metadata=buffer_meta))

    return merged





def load_and_split_document(file_path):
    """Load and split the document into chunks."""
    loader = UnstructuredLoader(file_path)
    docs = loader.load()

    docs = merge_small_docs(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
    )

    return splitter.split_documents(docs)


st.title("📄 Document Uploader + Chunk Generator (RAG Ready)")

st.write("Upload any document (PDF, DOCX, PPTX, Image, HTML, etc.) or paste a URL.")

# ---------------------------------------
# 1. File Upload
# ---------------------------------------
uploaded_file = st.file_uploader(
    "Upload your document",
    type=[
        "pdf", "docx", "doc", "pptx", "txt", "md",
        "html", "htm", "jpeg", "jpg", "png"
    ]
)

# ---------------------------------------
# 2. URL Input
# ---------------------------------------
url_input = st.text_input("Or enter a webpage URL (optional):")

process_button = st.button("Process")

# ---------------------------------------
# Processing Logic
# ---------------------------------------
if process_button:
    if uploaded_file:
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        st.success(f"File uploaded: {uploaded_file.name}")

        chunks = load_and_split_document(tmp_path)
        os.remove(tmp_path)

    elif url_input.strip():
        st.info("Downloading webpage...")

        response = requests.get(url_input)
        temp_path = "temp_url_file.html"

        with open(temp_path, "wb") as f:
            f.write(response.content)

        chunks = load_and_split_document(temp_path)
        os.remove(temp_path)

    else:
        st.error("Please upload a file or enter a URL.")
        st.stop()

    # ---------------------------------------
    # Display Chunks
    # ---------------------------------------
    st.subheader("📚 Extracted Chunks")

    st.write(f"Total chunks: **{len(chunks)}**")

    for i, chunk in enumerate(chunks):
        with st.expander(f"Chunk {i+1}"):
            st.write(chunk.page_content)
            # st.caption(chunk.metadata)
