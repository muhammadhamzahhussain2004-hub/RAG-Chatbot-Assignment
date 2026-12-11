from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_pages_into_chunks(pages, chunk_size, chunk_overlap, source_name, source_hash):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(chunk_overlap, max(0, chunk_size - 1)),
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = []
    chunk_number = 0
    for page in pages:
        for text in splitter.split_text(page["text"]):
            cleaned = text.strip()
            if not cleaned:
                continue
            chunk_number += 1
            chunks.append({
                "text": cleaned,
                "source": source_name,
                "source_hash": source_hash,
                "page": page.get("page"),
                "chunk_id": chunk_number,
            })
    return chunks
