from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(
    text: str,
    source_filename: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[dict]:
    """
    Split text into overlapping chunks.

    Returns a list of dicts:
        {"text": str, "source": str, "chunk_index": int}
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_text(text)
    return [
        {"text": chunk, "source": source_filename, "chunk_index": i}
        for i, chunk in enumerate(raw_chunks)
        if chunk.strip()
    ]
