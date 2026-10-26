import ollama
response = ollama.chat(model='llama3.2:3b', messages=[
    {'role': 'user', 'content': 'Reply with just: OK'}
])
print("Ollama:", response['message']['content'])

from sentence_transformers import SentenceTransformer
model = SentenceTransformer('BAAI/bge-small-en-v1.5')
vec = model.encode("test sentence")
print("Embedding shape:", vec.shape)

import chromadb
client = chromadb.Client()
collection = client.create_collection("test")
print("ChromaDB: collection created OK")

import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("Error SQL0803N occurred after upgrading to version 11.5.4.")
print("spaCy entities:", [(ent.text, ent.label_) for ent in doc.ents])
