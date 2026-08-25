

import streamlit as st
from dotenv import load_dotenv
import tempfile, os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
st.set_page_config(page_title="RAG Book Assistant")
st.title("📚 RAG Book Assistant")

# --- persistent chat history for this session ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- cache expensive resources so they don't reload on every rerun ---
@st.cache_resource
def load_embeddings():
    return MistralAIEmbeddings(model="mistral-embed")

@st.cache_resource
def load_llm():
    return ChatMistralAI(model="mistral-small-2506")

@st.cache_resource
def load_vectorstore(_embeddings):
    return Chroma(
        persist_directory="chroma_db",
        embedding_function=_embeddings
    )

uploaded_file = st.file_uploader("Upload a PDF book", type="pdf")

if uploaded_file and st.button("Create Vector Database"):
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        file_path = tmp_file.name

    with st.spinner("Processing document..."):
        docs = PyPDFLoader(file_path).load()
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        ).split_documents(docs)

        Chroma.from_documents(
            documents=chunks,
            embedding=load_embeddings(),
            persist_directory="chroma_db"
        )
    st.success("Vector database created!")
    st.cache_resource.clear()  # force vectorstore reload with new data

st.divider()

if os.path.exists("chroma_db"):
    embeddings = load_embeddings()
    llm = load_llm()
    vectorstore = load_vectorstore(embeddings)

    # kept exactly as your original MMR config
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful AI assistant.
Use ONLY the provided context to answer the question.
If the answer is not present in the context, say:
"I could not find the answer in the document." """),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}")
    ])

    st.subheader("Ask Questions From the Book")

    # --- render past conversation ---
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # --- chat-style input at the bottom ---
    query = st.chat_input("Enter your question")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.write(query)

        docs = retriever.invoke(query)
        context = "\n\n".join(d.page_content for d in docs)
        final_prompt = prompt.invoke({"context": context, "question": query})
        response = llm.invoke(final_prompt)

        st.session_state.messages.append({"role": "assistant", "content": response.content})
        with st.chat_message("assistant"):
            st.write(response.content)
else:
    st.info("Upload a PDF and create the vector database to start chatting.")