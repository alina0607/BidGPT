import glob, json, numpy as np
from PIL import Image
z=np.load('/Users/alina/code/brush-gpt/data/fixed_furpal/data.npz')
cats=[str(c) for c in z['cats']]; held={c for c,s in zip(cats, z['split']) if s=='held'}
A=json.load(open('variants.json'))['A']; cand={k for k,v in A.items() if v=="" and k not in set(cats)}
G=np.array([0.299,0.587,0.114],np.float32)
def thumb(t):
    g=(t.astype(np.float32)@G); g=np.asarray(Image.fromarray(g).resize((16,16),Image.BILINEAR),np.float32).ravel().copy()
    g-=g.mean(); return g/(np.linalg.norm(g)+1e-6)
names, th, thm = [], [], []
for f in sorted(glob.glob("/Users/alina/code/sell-anything/ml/data/kaggle_dl/repaint_*/inputs/shard_*.npz")):
    zz=np.load(f, allow_pickle=False)
    for s,i,t in zip(zz["source"],zz["id"],zz["target"]):
        k=f"{s}__{i}"
        if k in cand or k in held: names.append(k); th.append(thumb(t)); thm.append(thumb(t[:, ::-1]))
th, thm = np.array(th), np.array(thm); ix={k:j for j,k in enumerate(names)}
h=[ix[k] for k in held if k in ix]; c=[ix[k] for k in sorted(cand)]
print("held cats", len(held), "with crops", len(h), "candidates", len(c))
S_=np.maximum(th[c]@th[h].T, th[c]@thm[h].T)
best=S_.max(1); arg=S_.argmax(1)
for thr in (0.99,0.97,0.95,0.9): print(thr, int((best>=thr).sum()))
top=np.argsort(-best)[:12]
pairs=[(sorted(cand)[j], names[h[arg[j]]], round(float(best[j]),4)) for j in top]
for p in pairs: print(p)
# within candidates: near-duplicate pairs among themselves
C=th[c]@th[c].T; np.fill_diagonal(C,-1); print("candidate pairs >=0.97:", int((np.triu(C)>=0.97).sum()))
json.dump({"pairs": pairs, "best": best.tolist(), "cand": sorted(cand)}, open("dups.json","w"))
