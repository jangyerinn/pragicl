"""생성형 베이스라인 문장을 후보 6개 중 Qwen3-VL-Embedding-8B 코사인 유사도가 가장 높은 것에 대응.
  python scripts/map_generative_embed.py results/generative/pred_embed.json
"""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pragicl.retrieval import EmbeddingStore
from pragicl.backends import make_embedder
from pragicl.config import FrameworkConfig
G = [json.loads(l) for l in open("results/generative/gen.jsonl", encoding="utf-8")]
cands = sorted({c for r in G for c in r["candidates"]})
store = EmbeddingStore(None, "cache/emb_Qwen3-VL-Embedding-8B_px200704.npz")
need = [t for t in cands + [r["gen"] for r in G] if t not in store.txt]
print("후보", len(cands), "캐시 없는 텍스트", len(need), flush=True)
if need:
    store.embedder = make_embedder("qwen", FrameworkConfig())
    for i, t in enumerate(need):
        store.text_vec(t)
        if i % 500 == 0: print(i, flush=True)
out = {}
for r in G:
    g = store.text_vec(r["gen"]); C = np.stack([store.text_vec(c) for c in r["candidates"]])
    out[r["exemplar_id"]] = r["candidates"][int(np.argmax(C @ g))]
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
print("저장", sys.argv[1])
