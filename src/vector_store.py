from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders.csv_loader import CSVLoader

from dotenv import load_dotenv
import os
load_dotenv()
 

class VectorStoreBuilder:
    def __init__(self, csv_path:str, presistent_dir:str="chroma_db"):
        self.csv_path = csv_path
        self.persistent_dir = presistent_dir
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
    def build_and_save_vectorstore(self):
        # Load CSV documents
        loader = CSVLoader(file_path=self.csv_path, encoding="utf-8", metadata_columns=[])
        documents = loader.load()

        # Split documents into smaller chunks   
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = text_splitter.split_documents(documents)

        # Create or load Chroma vector store
        vectorstore = Chroma.from_documents(documents=docs, embedding=self.embeddings, persist_directory=self.persistent_dir)

        # Persist the vector store to disk
        vectorstore.persist()
        
    def load_vectorstore(self):
        # Load existing Chroma vector store
        vectorstore = Chroma(persist_directory=self.persistent_dir, embedding_function=self.embeddings)
        return vectorstore