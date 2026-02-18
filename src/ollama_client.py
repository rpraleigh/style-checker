import httpx
import ollama

EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_HOST = "http://localhost:11434"


def check_ollama_connection() -> bool:
    try:
        httpx.get(f"{OLLAMA_HOST}/api/tags", timeout=3.0)
        return True
    except Exception:
        return False


def list_models() -> list[str]:
    """Return list of locally available model names from Ollama."""
    try:
        response = ollama.list()
        models = response.get("models", [])
        return [m["model"] for m in models]
    except Exception:
        return []


def get_embedding(text: str) -> list[float]:
    """Embed a single string using Ollama's embedding endpoint."""
    response = ollama.embeddings(model=EMBEDDING_MODEL, prompt=text)
    return response["embedding"]


def generate_response(model: str, prompt: str) -> str:
    """Send a prompt to the selected Ollama model and return the response."""
    response = ollama.generate(model=model, prompt=prompt, stream=False)
    return response["response"]
