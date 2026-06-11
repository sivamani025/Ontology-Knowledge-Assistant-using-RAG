# Ontology Knowledge Assistant using RAG

## Overview

Ontology Knowledge Assistant is a Retrieval-Augmented Generation (RAG) application that enables users to ask natural language questions about ontology concepts and receive context-aware answers grounded in ontology textbooks and reference documents.

The system processes ontology PDFs, converts them into semantic embeddings, stores them in a FAISS vector database, retrieves the most relevant content for a query, and uses a local Large Language Model (LLM) through Ollama to generate answers with source references.

---

## Features

* PDF-based knowledge ingestion
* Intelligent document chunking
* Semantic search using embeddings
* FAISS vector database
* Local LLM inference using Ollama and Mistral
* Context-aware question answering
* Source citation support
* Evaluation metrics dashboard
* Streamlit web interface
* Extensible architecture for Hybrid Search and GraphRAG

---

## System Architecture

```text
Ontology PDFs
      │
      ▼
Document Loader
      │
      ▼
Chunking
      │
      ▼
Sentence Transformer Embeddings
      │
      ▼
FAISS Vector Database
      │
      ▼
Retriever
      │
      ▼
Mistral (Ollama)
      │
      ▼
Answer + Source Citations
```

---

## Tech Stack

### Programming Language

* Python

### LLM & RAG

* LangChain
* Ollama
* Mistral

### Embeddings

* Sentence Transformers
* all-MiniLM-L6-v2

### Vector Database

* FAISS

### Frontend

* Streamlit

### Evaluation

* BLEU Score
* Recall@K
* Semantic Similarity
* Retrieval Latency
* Generation Latency

---

## Dataset

The knowledge base consists of ontology-related textbooks and reference documents, including:

* An Introduction to Ontology
* Introduction to Ontology Engineering
* Ontology or the Theory of Being
* Theory and Practicals of Ontology
* What is an Ontology?

These documents are converted into semantic chunks and indexed inside a FAISS vector database.

---

## Learning Outcomes

This project demonstrates:

* Retrieval-Augmented Generation (RAG)
* Vector Databases
* Semantic Search
* Embedding Models
* Local LLM Deployment
* LangChain Workflows
* Evaluation of RAG Systems
* Streamlit Application Development

---

## Author

Sivamani Prodduturi

Artificial Intelligence | Machine Learning | Generative AI | Data Science
