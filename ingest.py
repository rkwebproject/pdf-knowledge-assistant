import os
import sys


from pypdf import PdfReader

from db import collection, embed

CHUNK_SIZE = 800    # characters
OVERLAP = 150       # chunks ke beech overlap

def chunk_text(text: str) -> list[str]:
    text = " " . join(text.split())
    chunks, start = [], 0
    while start < len(text):
        piece = text[start : start + CHUNK_SIZE]
        if len(piece) > 50:
            chunks.append(piece)
        if start + CHUNK_SIZE >= len(text):
            break
        start += CHUNK_SIZE - OVERLAP
    return chunks


def ingest_pdf(path: str) -> int:
    name = os.path.basename(path)
    reader = PdfReader(path)

    ids, docs, metas = [], [], []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{name}-p{page_no}-c{i}")
            docs.append(chunk)
            metas.append({"source": name, "page": page_no})
        if not docs:
            return 0
    collection.delete(where={"source": name})
    collection.upsert(
        ids=ids,
        documents=docs,
        embeddings=embed(docs, "document"),
        metadatas=metas
    )
    return len(docs)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(f"{path}: {ingest_pdf(path)} chunks indexed")
