from db import collection, embed

POSITIVE = [
    "What are Rahul's achievements?",
    "What are Rahul's skills?",
    "How many paid leaves do employees get?",
    "What is the notice period?",
    "How many days can employees work from home?",
    "What is the health insurance cover?",
    "Leave policy kya hai?",
    "Notice period kitna hota hai?",
]
NEGATIVE = [
    "What is the price of Bitcoin?",
    "Who won the cricket world cup?",
    "Give me a recipe for biryani",
    "What is the capital of France?",
]


def top_score(q):
    res = collection.query(query_embeddings=embed([q], "query"), n_results=1)
    return round(1 - res["distances"][0][0], 3)


pos = [top_score(q) for q in POSITIVE]
neg = [top_score(q) for q in NEGATIVE]
print("POSITIVE:", pos, "| min =", min(pos))
print("NEGATIVE:", neg, "| max =", max(neg))