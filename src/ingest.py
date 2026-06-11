from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import os

pdf_folder = r"C:\Users\SIVAMANI\Desktop\Projects\Ontology Knowledge Assistant using RAG\Data\Pdfs"

documents = []

for file in os.listdir(pdf_folder):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(
            os.path.join(pdf_folder, file)
        )
        documents.extend(loader.load())


splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)


#sentence-transformers/all-MiniLM-L6-v2
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

vectorstore.save_local(
    "Vector-DB/faiss_index"
)

print("Vector DB created")
vectorstore.save_local("../Vector-DB/faiss_index")

print("Vector DB saved successfully")