import os, json, argparse
import numpy as np, pandas as pd, torch
from torchvision.models.video import r3d_18, R3D_18_Weights
from degradations import apply_temporal_dropout, apply_spatial_degradation
MEAN=torch.tensor([0.43216,0.394666,0.37645]).view(3,1,1,1)
STD =torch.tensor([0.22803,0.22145,0.216989]).view(3,1,1,1)
TR={1:0.15,2:0.30,3:0.50}
def degrade(t,k,s):
    if k=="clean": return t
    if k=="temporal": return apply_temporal_dropout(t,TR[s])
    return apply_spatial_degradation(t,s)
p=argparse.ArgumentParser()
p.add_argument("--cache",required=True); p.add_argument("--out",required=True)
p.add_argument("--batch-size",type=int,default=64)
a=p.parse_args(); os.makedirs(a.out,exist_ok=True)
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
P=np.load(f"{a.cache}/pixels.npy"); meta=pd.read_csv(f"{a.cache}/meta.csv")
verbs=sorted(meta.raw_verb.unique()); lm={int(v):i for i,v in enumerate(verbs)}
json.dump(lm,open(f"{a.out}/label_map.json","w"))
y=np.array([lm[int(v)] for v in meta.raw_verb]); np.save(f"{a.out}/y.npy",y)
model=r3d_18(weights=R3D_18_Weights.DEFAULT).to(dev).eval(); model.fc=torch.nn.Identity()
for prm in model.parameters(): prm.requires_grad=False
conds=[("clean",2)]+[(k,s) for k in ["temporal","spatial"] for s in [1,2,3]]
with torch.no_grad():
    for k,s in conds:
        feats=[]
        for i in range(0,len(P),a.batch_size):
            u8=P[i:i+a.batch_size]
            t=torch.tensor(u8,dtype=torch.float32).permute(0,4,1,2,3)/255.0  # (B,C,T,H,W)
            t=torch.stack([degrade(x,k,s) for x in t])
            t=(t-MEAN)/STD
            feats.append(model(t.to(dev)).cpu().numpy())
        X=np.concatenate(feats); np.save(f"{a.out}/X_{k}_sev{s}.npy",X)
        print(f"{k}_sev{s}: {X.shape}")
