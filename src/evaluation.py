import time
import pandas as pd

from nltk.translate.bleu_score import sentence_bleu
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM


# =====================================
# Load Models
# =====================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "C:/Users/SIVAMANI/Desktop/Projects/Ontology Knowledge Assistant using RAG/Vector-DB/faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

llm = OllamaLLM(
    model="mistral"
)

semantic_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# =====================================
# Evaluation Dataset
# =====================================

evaluation_set = [
    {
        "question": "What is ontology?",
        "expected_phrase": "formal specification",
        "reference_answer": "Ontology is a formal specification of a conceptualization."
    },
    {
        "question": "What is ontology engineering?",
        "expected_phrase": "ontology development",
        "reference_answer": "Ontology engineering is the process of designing, building and maintaining ontologies."
    },
    {
        "question": "What is a class in ontology?",
        "expected_phrase": "class",
        "reference_answer": "A class represents a category or concept within an ontology."
    },
    {
        "question": "What is an instance in ontology?",
        "expected_phrase": "instance",
        "reference_answer": "An instance is a specific member of a class."
    },
    {
        "question": "What is a property in ontology?",
        "expected_phrase": "property",
        "reference_answer": "A property defines attributes or relationships between ontology entities."
    }
]

results = []

recall_hits = 0

total_bleu = 0
total_similarity = 0

retrieval_times = []
generation_times = []

print("\nRunning Evaluation...\n")

for item in evaluation_set:

    question = item["question"]
    expected_phrase = item["expected_phrase"]
    reference_answer = item["reference_answer"]

    # ==========================
    # Retrieval Evaluation
    # ==========================

    retrieval_start = time.time()

    docs = db.similarity_search(
        question,
        k=5
    )

    retrieval_time = time.time() - retrieval_start

    retrieval_times.append(retrieval_time)

    retrieved_text = " ".join(
        [doc.page_content.lower() for doc in docs]
    )

    recall_hit = (
        expected_phrase.lower()
        in retrieved_text
    )

    if recall_hit:
        recall_hits += 1

    # ==========================
    # RAG Prompt
    # ==========================

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
Answer only using the context below.

Context:
{context}

Question:
{question}

Answer:
"""

    generation_start = time.time()

    generated_answer = llm.invoke(prompt)

    generation_time = time.time() - generation_start

    generation_times.append(generation_time)

    # ==========================
    # BLEU Score
    # ==========================

    reference_tokens = [
        reference_answer.lower().split()
    ]

    generated_tokens = (
        generated_answer.lower().split()
    )

    bleu = sentence_bleu(
        reference_tokens,
        generated_tokens
    )

    total_bleu += bleu

    # ==========================
    # Semantic Similarity
    # ==========================

    ref_embedding = semantic_model.encode(
        [reference_answer]
    )

    gen_embedding = semantic_model.encode(
        [generated_answer]
    )

    similarity = cosine_similarity(
        ref_embedding,
        gen_embedding
    )[0][0]

    total_similarity += similarity

    results.append({
        "Question": question,
        "Recall_Hit": recall_hit,
        "BLEU": round(bleu, 4),
        "Semantic_Similarity": round(similarity, 4),
        "Retrieval_Time": round(retrieval_time, 3),
        "Generation_Time": round(generation_time, 3)
    })

# =====================================
# Final Metrics
# =====================================

recall_at_5 = (
    recall_hits /
    len(evaluation_set)
)

avg_bleu = (
    total_bleu /
    len(evaluation_set)
)

avg_similarity = (
    total_similarity /
    len(evaluation_set)
)

avg_retrieval = (
    sum(retrieval_times) /
    len(retrieval_times)
)

avg_generation = (
    sum(generation_times) /
    len(generation_times)
)

avg_latency = (
    avg_retrieval +
    avg_generation
)

# =====================================
# Print Results
# =====================================

print("=" * 60)
print("RAG EVALUATION REPORT")
print("=" * 60)

print(f"Questions Tested       : {len(evaluation_set)}")
print(f"Recall@5               : {recall_at_5:.2%}")
print(f"Average BLEU Score     : {avg_bleu:.4f}")
print(f"Semantic Similarity    : {avg_similarity:.4f}")
print(f"Avg Retrieval Time     : {avg_retrieval:.3f} sec")
print(f"Avg Generation Time    : {avg_generation:.3f} sec")
print(f"Avg Total Latency      : {avg_latency:.3f} sec")

# =====================================
# Save CSV
# =====================================

df = pd.DataFrame(results)

df.to_csv(
    "../evaluation_results.csv",
    index=False
)

print("\nSaved:")
print("../evaluation_results.csv")