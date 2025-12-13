
from utils import get_retriever
from utils import load_or_create_vectorstore
from utils import response_chain
import streamlit as st


st.set_page_config(page_title="🎥 YouTube RAG Chatbot", layout="wide")

# Create a title for the app
st.title("🤖 Chat with your favourite Youtube Video")

st.sidebar.markdown("About this chatbot")

with st.sidebar.form("chat_form"):  
    st.write("Enter YouTube video link to start chatting with the bot.")
    name = st.text_input("Put youtube link", placeholder="https://www.youtube.com/watch?v=jDFpEnJeSVg")
    submit_button = st.form_submit_button("Start Chatting")
    if submit_button:
        video_id = name.split("v=")[-1]
        st.session_state.video_id = video_id
        vectorstore = load_or_create_vectorstore(st.session_state.video_id)
        if vectorstore:
            retriever = get_retriever(vectorstore)
            st.session_state.retriever = retriever
            st.success("Video processed successfully! You can now start chatting.")

if "messages" not in st.session_state:
    st.session_state.messages = []


# -------- DISPLAY ALL PREVIOUS MESSAGES FIRST --------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# Chat input
if question := st.chat_input("Ask a question about the video:"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": question})

    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(question)
    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            main_chain = response_chain(st.session_state.retriever)
            response = main_chain.invoke(question)
            st.markdown(response)
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})