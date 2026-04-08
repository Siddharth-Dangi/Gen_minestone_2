from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter

def create_vectorstore():
    loader = TextLoader("data/pedagogy.txt")
    docs = loader.load()

    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings()
    db = Chroma.from_documents(chunks, embeddings, persist_directory="db")

    return db

def get_retriever():
    embeddings = HuggingFaceEmbeddings()
    db = Chroma(persist_directory="db", embedding_function=embeddings)
    return db.as_retriever()