import os, argparse
import numpy as np, pandas as pd, torch
from dataset import EgocentricVerbDataset
p = argparse.ArgumentParser()
p.add_argument("--csv", required=True); p.add_argument("--video-dir", required=True)
p.add_argument("--out", required=True); p.add_argument("--limit", type=int, default=0)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
ds = EgocentricVerbDataset(a.csv, a.video_dir, num_frames=8, target_size=(112,112))
n = len(ds) if a.limit==0 else min(a.limit, len(ds))
buf, meta = [], []
for i in range(n):
    t, lab, vid = ds[i]
    u8 = (t*255).round().clamp(0,255).to(torch.uint8).permute(1,2,3,0).numpy()  # (T,H,W,C)
    buf.append(u8); meta.append((i, vid, int(lab.item())))
    if (i+1)%200==0: print(f"{i+1}/{n}")
np.save(f"{a.out}/pixels.npy", np.stack(buf))
pd.DataFrame(meta, columns=["idx","video_id","raw_verb"]).to_csv(f"{a.out}/meta.csv", index=False)
print("cached pixels:", np.stack(buf).shape)
