from retrieve import search

# (sawal, jis file mein jawab hai, jis page par jawab hai)
TESTS = [
    ("Leave policy kya hai?", "mera_file.pdf", 3),
    ("Notice period kitna hota hai?", "mera_file.pdf", 7),
    # ... 15 tak badhao
]

# Aise sawal jinka jawab documents mein NAHI hai
NEGATIVE = [
    "What is the price of Bitcoin?",
    "Who won the cricket world cup?",
    "Give me a recipe for biryani",
]

hits = 0
for question, source, page in TESTS:
    results = search(question, k=3)
    hit = any(r["source"] == source and r["page"] == page for r in results)
    hits += hit
    top = results[0]["score"] if results else None
    print(f"{'HIT ' if hit else 'MISS'} | top_score={top} | {question}")

print(f"\nHit rate (top 3): {hits}/{len(TESTS)}")

correct_refusals = 0
for q in NEGATIVE:
    results = search(q, k=3)
    ok = len(results) == 0
    correct_refusals += ok
    scores = [r["score"] for r in results]
    print(f"{'OK  ' if ok else 'LEAK'} | scores={scores} | {q}")

print(f"\nNegative tests passed: {correct_refusals}/{len(NEGATIVE)}")