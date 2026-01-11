from rag.loader import load_pdf_text

chunks = load_pdf_text("data/sample.pdf")

print("Total chunks:", len(chunks))
print("\nFirst chunk:\n")
print(chunks[0])
