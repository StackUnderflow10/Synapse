import json, os, numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
with open("debug/stored_chunks.json", encoding="utf-8") as f:
    stored = json.load(f)

texts = [s["document"] for s in stored]
for i, s in enumerate(stored):
    pref = f"Section: {s['metadata']['section']}\n\n"
    if texts[i].startswith(pref):
        texts[i] = texts[i][len(pref):]

q = "Represent this sentence for searching relevant passages: What is the main contribution of the paper?"
q_emb = model.encode(q, normalize_embeddings=True)
d_embs = model.encode(texts, normalize_embeddings=True)

sims = [(i, np.dot(q_emb, d_embs[i])) for i in range(len(stored))]
sims.sort(key=lambda x: -x[1])

print("Original Text Ranking for Query 1:")
for rank, (i, s) in enumerate(sims, 1):
    doc_id = stored[i]["id"]
    sec = stored[i]["metadata"]["section"]
    page = stored[i]["metadata"]["page"]
    print(f"{rank:>2}. sim={s:.4f} {doc_id:<22} sec={sec:<25} p={page:>2}")
