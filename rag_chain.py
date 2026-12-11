from groq import Groq
from .embeddings import get_embedding_model

SYSTEM_PROMPT = """You are a careful document-grounded assistant.
Answer the user's question using ONLY the supplied context passages.
If the context does not contain enough information, clearly say:
"I couldn't find this information in the uploaded documents."
Do not invent facts, page numbers, quotations, or sources.
You may explain the retrieved information in clear, helpful language.
When useful, mention the source filename and page number shown in the context.
"""

def answer_question(question, vector_store, api_key, model_name, top_k=4, allowed_sources=None):
    if not question.strip():
        raise ValueError("Please enter a question.")
    if vector_store.size == 0:
        raise ValueError("No documents are indexed yet.")
    embedding_model = get_embedding_model()
    query_vector = embedding_model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )
    matches = vector_store.search(query_vector, top_k=top_k, allowed_sources=allowed_sources)
    if not matches:
        return {
            "answer": "I couldn't find relevant information in the selected uploaded documents.",
            "sources": [],
        }

    context_parts = []
    for i, item in enumerate(matches, 1):
        location = f"page {item['page']}" if item.get("page") else "TXT document"
        context_parts.append(
            f"[Source {i}: {item['source']}, {location}]\n{item['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{question}"},
        ],
    )
    answer = completion.choices[0].message.content or "I couldn't generate an answer."
    sources = [
        {
            "source": item["source"],
            "page": item.get("page"),
            "text": item["text"],
            "score": item.get("score"),
        }
        for item in matches
    ]
    return {"answer": answer, "sources": sources}
