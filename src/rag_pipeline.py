from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

# =========================
# Load Embeddings
# =========================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# Load FAISS
# =========================

db = FAISS.load_local(
    "C:/Users/SIVAMANI/Desktop/Projects/Ontology Knowledge Assistant using RAG/Vector-DB/faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# =========================
# Load Ollama Model
# =========================

llm = OllamaLLM(
    model="mistral"
)

# =========================
# Ask Question Function
# =========================

def ask_question(question):

    docs = db.similarity_search(
        question,
        k=5
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are an ontology expert.

Answer ONLY from the provided context.

If the answer cannot be found,
say:

"I could not find that in the ontology documents."

Context:
{context}

Question:
{question}

Answer:
"""

    answer = llm.invoke(prompt)

    return answer, docs