from db import collection, embed

MIN_SCORE = 0.4

def search(query: str, k: int = 4, source: str | None = None) -> list[dict]:
    total = collection.count()
    if total == 0:
        return []

    kwargs = {
        "query_embeddings": embed([query], "query"),
        "n_results": min(k, total),
    }

    if source:
        kwargs["where"] = {"source": source}    # metadata filter

    res = collection.query(**kwargs)

    results = []

    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        score = 1 - dist        # cosine distance ko similarity mein badlo
        if score >= MIN_SCORE:
            results.append({
                "text": doc,
                "source": meta["source"],
                "page": meta["page"],
                "score": round(score, 3)
            })
    return results


def list_sources() -> list[str]:
    metas = collection.get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metas})
