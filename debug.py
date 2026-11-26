from db import collection, embed
from retrieve import list_sources, MIN_SCORE

print("Chunks:", collection.count())
print("Sources:", list_sources())
print("Collection config:", collection.metadata)
print("MIN_SCORE:", MIN_SCORE)

q = "What is the health insurance cover?"
res = collection.query(
    query_embeddings=embed([q], "query"),
    n_results=min(4, max(collection.count(), 1)),
)
for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
    print(f"\nraw_distance={dist:.3f} score={1 - dist:.3f} | {meta}\n  {doc[:120]}")