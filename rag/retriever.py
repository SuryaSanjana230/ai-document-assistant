from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve(query, index, chunks, k=4):
    q_embedding = model.encode([query])
    distances, indices = index.search(np.array(q_embedding), k)

    results = []
    for i in indices[0]:
        results.append(chunks[i])

    return results

