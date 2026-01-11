import sys
import os
sys.path.append(os.getcwd())

import streamlit as st
from rag.loader import load_pdf_text
from rag.vector_store import create_vector_store
from rag.retriever import retrieve
from rag.llm import get_answer
import tempfile

st.set_page_config(page_title="AI Document Assistant", layout="wide")

st.markdown("""
<style>
.title {
    font-size: 40px;
    font-weight: bold;
    color: #6366F1;
}
.subtitle {
    font-size: 18px;
    color: #9CA3AF;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title'>📄 AI Document Assistant</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload a PDF and ask questions from it</div>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    st.success("PDF uploaded")

    with st.spinner("Processing document..."):
        chunks = load_pdf_text(pdf_path)
        index, _ = create_vector_store(chunks)

    st.success("Document ready")

    query = st.text_input("Ask a question")

    if query:
        with st.spinner("Thinking..."):
            top_chunks = retrieve(query, index, chunks)
            context = "\n".join(top_chunks)
            answer = get_answer(query, context)

        st.markdown("### 📌 Answer")
        st.write(answer)
