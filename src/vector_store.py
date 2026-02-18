from typing import List

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings

from src.ollama_client import get_embedding

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "style_guides"


class OllamaEmbeddingFunction(EmbeddingFunction):
    """ChromaDB-compatible embedding function backed by Ollama."""

    def __call__(self, input: Documents) -> Embeddings:
        return [get_embedding(doc) for doc in input]


def init_vector_store() -> chromadb.Collection:
    """
    Initialize (or reconnect to) the persistent ChromaDB collection.
    Returns the collection object.
    """
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=OllamaEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def clear_collection(collection: chromadb.Collection) -> None:
    """Delete all documents from the collection."""
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])


def ingest_chunks(collection: chromadb.Collection, chunks: list[dict]) -> None:
    """
    Embed and insert chunks into the collection.
    Each chunk dict must have keys: text, source, chunk_index.
    """
    if not chunks:
        return

    documents = [c["text"] for c in chunks]
    metadatas = [{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks]
    ids = [f"{c['source']}__chunk_{c['chunk_index']}" for c in chunks]

    collection.add(documents=documents, metadatas=metadatas, ids=ids)


def retrieve_chunks(
    collection: chromadb.Collection,
    query: str,
    n_results: int = 5,
) -> list[dict]:
    """
    Retrieve the top-n most relevant chunks for a query string.
    Returns list of dicts with keys: text, source, distance.
    """
    count = collection.count()
    if count == 0:
        return []

    actual_n = min(n_results, count)
    results = collection.query(
        query_texts=[query],
        n_results=actual_n,
        include=["documents", "metadatas", "distances"],
    )

    output = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append({"text": doc, "source": meta["source"], "distance": dist})
    return output
