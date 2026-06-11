from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "C:/Users/SIVAMANI/Desktop/Projects/Ontology Knowledge Assistant using RAG/Vector-DB/faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

query = "What is ontology?"

results = db.similarity_search(query, k=3)

for i, doc in enumerate(results, 1):
    print("\n" + "="*50)
    print(f"Result {i}")
    print("="*50)
    print(doc.page_content[:1000])