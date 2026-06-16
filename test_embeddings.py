from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
code_chunks = [
    "def add_user(name, email): db.insert({'name': name, 'email': email})",
    "def create_account(username, mail): users.save(username, mail)",
    "def calculate_fibonacci(n): return n if n <= 1 else calculate_fibonacci(n-1) + calculate_fibonacci(n-2)",
]
embeddings = model.encode(code_chunks)
print(f"Each embedding has {len(embeddings[0])} numbers")
print(f"Shape: {embeddings.shape}")

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

sim_1_2 = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
sim_1_3 = cosine_similarity([embeddings[0]], [embeddings[2]])[0][0]

print(f"\nSimilarity between add_user and create account: {sim_1_2:.3f}")
print(f"Similarity between add_user and calculate fibonacci: {sim_1_3:.3f}")
print("\nHigher = more similar. Does this makes sense?")