import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_pdf_text(pdf_path):
    full_text = ""

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            print(f"Page {i} extracted length:", 0 if text is None else len(text))
            if text:
                full_text += text + "\n"

    if not full_text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_text(full_text)
    print("Total chunks:", len(chunks))
    return chunks
