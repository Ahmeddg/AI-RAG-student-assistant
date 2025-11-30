from typing import List
import requests
from config import OLLAMA_URL

def embed_text(texts: List[str]):
    """
    Generate embeddings using Ollama's nomic-embed-text model.
    Returns a list of vectors.
    """
    url = f"{OLLAMA_URL}/api/embed"

    embeddings = []
    for text in texts:
        payload = {
            "model": "nomic-embed-text",
            "input": text,
        }
        resp = requests.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

        if "embeddings" in data:
            # Ollama returns embeddings as a list, get the first one for single input
            vectors = data["embeddings"]
            if isinstance(vectors, list) and len(vectors) > 0:
                vector = vectors[0]
                if isinstance(vector, str):
                    # If stringified JSON, parse
                    import json
                    vector = json.loads(vector)
                embeddings.append(vector)
            else:
                raise RuntimeError(f"Invalid embedding format from Ollama: {vectors}")
        else:
            raise RuntimeError(f"No embedding returned from Ollama for text: {text}")

    return embeddings
