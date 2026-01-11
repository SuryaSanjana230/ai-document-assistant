from rag.loader import load_pdf_text
from rag.vector_store import create_vector_store
from rag.retriever import retrieve
from rag.llm import get_answer

chunks = load_pdf_text("data/sample.pdf")
index, _ = create_vector_store(chunks)

query = "What is this paper about?"

top_chunks = retrieve(query, index, chunks)

context = "\n".join(top_chunks)

answer = get_answer(query, context)

print("Question:", query)
print("\nAnswer:\n", answer)
