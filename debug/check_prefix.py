import json, os

path = os.path.join(os.path.dirname(__file__), "stored_chunks.json")
with open(path, encoding="utf-8") as f:
    stored = json.load(f)

n = len(stored)
any_prefix = sum(s["document"].startswith("Section: ") for s in stored)
exact_prefix = sum(
    s["document"].startswith(f"Section: {s['metadata']['section']}\n\n")
    for s in stored
)

print(f"chunks: {n}")
print(f"start with 'Section: ':          {any_prefix}")
print(f"match the exact expected prefix: {exact_prefix}")
for s in stored[:3]:
    print(repr(s["document"][:120]))