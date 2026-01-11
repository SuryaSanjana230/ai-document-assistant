import ollama

def get_answer(query, context):
    prompt = f"""
You are a helpful AI assistant. Use the following context to answer.

Context:
{context}

Question:
{query}

Answer clearly:
"""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]
