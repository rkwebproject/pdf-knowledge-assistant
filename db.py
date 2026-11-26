import chromadb
from chromadb.config import Settings
from openai import OpenAI

ollama = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
EMBED_MODEL = "nomic-embed-text"


# PersistentClient data disk par "chroma_db" folder mein save karta hai
_client = chromadb.PersistentClient(
    path="chroma_db", settings=Settings(anonymized_telemetry=False)
)


# cosine similarity use karne ke liye
collection = _client.get_or_create_collection(
    name="documents", metadata={"hnsw:space": "cosine"}
)



def embed(texts: list[str], kind: str) -> list[list[float]]:
    """kind = 'document' ya 'query'. nomic-embed-text ko ye prefix chahiye hote hain."""
    prefix = "search_document: " if kind == "document" else "search_query: "
    vectors = []
    for i in range(0, len(texts), 16):  # chhote batches mein bhejo
        batch =[prefix + t for t in texts[i : i + 16]]
        resp = ollama.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors += [d.embedding for d in resp.data]
    return vectors

