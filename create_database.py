from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
load_dotenv()

data=PyPDFLoader("document loaders/RNN.pdf")


docs=data.load()

splitter=RecursiveCharacterTextSplitter(
    chunk_size=800,    
    chunk_overlap=100
)
chunks=splitter.split_documents(docs)

embedding_model=MistralAIEmbeddings(
    model="mistral-embed")

print("Pages:", len(docs))
print("Chunks:", len(chunks))

vectorstore=Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db",
)