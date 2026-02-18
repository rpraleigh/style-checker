import chromadb

from src.ollama_client import generate_response
from src.vector_store import retrieve_chunks

SYSTEM_INSTRUCTION = """You are a strict technical writing style checker.

CRITICAL INSTRUCTIONS:
- You MUST evaluate the provided document ONLY against the style guide rules given below in the STYLE GUIDE EXCERPTS section.
- You MUST NOT apply any general writing knowledge, personal preferences, or external style standards (such as APA, Chicago, or the Microsoft Writing Style Guide) unless they are explicitly stated in the provided style guide excerpts.
- If a potential issue is not addressed by the provided style guide excerpts, do NOT flag it.
- For each violation you identify, cite the specific style guide rule that it violates, using a direct quote from the style guide excerpt.
- If the document fully complies with all of the provided style guide excerpts, say so explicitly.
- Structure your response with these three sections:
  1. Summary — overall compliance assessment in 2–4 sentences
  2. Violations Found — each violation on its own line, with the rule quoted from the style guide
  3. Compliant Areas — aspects of the document that conform to the style guide
"""


def build_prompt(document_text: str, retrieved_chunks: list[dict]) -> str:
    chunks_block = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in retrieved_chunks
    )
    return f"""{SYSTEM_INSTRUCTION}

=== STYLE GUIDE EXCERPTS (your ONLY reference) ===

{chunks_block}

=== END OF STYLE GUIDE EXCERPTS ===

=== DOCUMENT TO ANALYZE ===

{document_text}

=== END OF DOCUMENT ===

Now analyze the document strictly against the style guide excerpts above. Begin your analysis:"""


def run_analysis(
    model: str,
    vector_store: chromadb.Collection,
    document_text: str,
    n_chunks: int = 5,
) -> tuple[str, list[dict]]:
    """
    Full RAG pipeline:
    1. Use the document text as the query to retrieve relevant style guide chunks.
    2. Build a strict prompt combining the chunks and the document.
    3. Send to the selected Ollama model.
    4. Return (response_text, retrieved_chunks).
    """
    query = document_text[:1500]
    chunks = retrieve_chunks(vector_store, query=query, n_results=n_chunks)

    if not chunks:
        return (
            "No style guide content found in the vector store. "
            "Please upload style guide documents in Step 2 first.",
            [],
        )

    prompt = build_prompt(document_text, chunks)
    response = generate_response(model=model, prompt=prompt)
    return response, chunks
