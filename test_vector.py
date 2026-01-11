from rag.loader import load_pdf_text
from rag.vector_store import create_vector_store

chunks = load_pdf_text("data/sample.pdf")

index, embeddings = create_vector_store(chunks)

print("Chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Vectors in FAISS:", index.ntotal)
