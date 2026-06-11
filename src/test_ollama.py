from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="mistral")

response = llm.invoke(
    "What is ontology?"
)

print(response)