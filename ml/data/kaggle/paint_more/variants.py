import glob, sys, collections, json
import numpy as np
from PIL import Image
sys.path.insert(0, "/Users/alina/code/photo-to-painting-dataset")
from photo2painting.ingest import measure
from photo2painting.rules import reasons
cats=set(str(c) for c in np.load('/Users/alina/code/sell-anything/ml/data/kaggle/gen_pal/data/furpal/data.npz')['cats'])
res={"A":{}, "B":{}}
for f in sorted(glob.glob("/Users/alina/code/sell-anything/ml/data/kaggle_dl/repaint_*/inputs/shard_*.npz")):
    z=np.load(f, allow_pickle=False)
    for s,i,t,tr,p in zip(z["source"],z["id"],z["target"],z["tri"],z["points"]):
        k=f"{s}__{i}"; p=p.astype(np.float64)
        m1=(tr==1).astype(np.float32)                      # A: plain, the crop is the photo
        res["A"][k]=reasons(measure(Image.fromarray(t),m1,p),p,m1)["whole"]
        m2=(tr!=0).astype(np.float32)                      # B: outside-photo counted as cat (only background cuts)
        res["B"][k]=reasons(measure(Image.fromarray(t),m2,p),p,m2)["whole"]
for v,r in res.items():
    for name,sel in (("painted",lambda k:k in cats),("unpainted",lambda k:k not in cats)):
        ks=[k for k in r if sel(k)]; ok=[k for k in ks if r[k]==""]
        print(v,name,len(ok),dict(collections.Counter(k.split('__')[0] for k in ok)),collections.Counter(x for k in ks for x in r[k].split('; ') if x).most_common(3))
json.dump(res,open("variants.json","w"))
