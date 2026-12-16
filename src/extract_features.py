import os, json, argparse
import numpy as np
import pandas as pd
import torch
from torchvision.models.video import r3d_18, R3D_18_Weights
from dataset import EgocentricVerbDataset
from degradations import apply_temporal_dropout, apply_spatial_degradation

# Kinetics-400 stats expected by torchvision's pretrained video ResNets
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3,1,1,1)
STD  = torch.tensor([0.22803, 0.22145, 0.216989]).view(3,1,1,1)
TEMPORAL_RATES = {1: 0.15, 2: 0.30, 3: 0.50}

def degrade(t, kind, severity):
    if kind == "clean":    return t
    if kind == "temporal": return apply_temporal_dropout(t, TEMPORAL_RATES[severity])
    if kind == "spatial":  return apply_spatial_degradation(t, severity)
    raise ValueError(kind)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--video-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--degradation", choices=["clean","temporal","spatial"], default="clean")
    p.add_argument("--severity", type=int, choices=[1,2,3], default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="0 = all rows")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type=="cuda" else "")

    ds = EgocentricVerbDataset(args.csv, args.video_dir, num_frames=8, target_size=(112,112))
    n = len(ds) if args.limit == 0 else min(args.limit, len(ds))

    verbs = sorted(ds.df["verb_class"].unique().tolist())
    label_map = {int(v): i for i, v in enumerate(verbs)}
    os.makedirs(args.out, exist_ok=True)
    json.dump(label_map, open(os.path.join(args.out, "label_map.json"), "w"), indent=2)

    model = r3d_18(weights=R3D_18_Weights.DEFAULT).to(device).eval()
    model.fc = torch.nn.Identity()          # output (B, 512) features
    for prm in model.parameters(): prm.requires_grad = False

    feats, meta, batch = [], [], []
    with torch.no_grad():
        for i in range(n):
            t, lab, vid = ds[i]
            t = degrade(t, args.degradation, args.severity)   # pixel-level, on [0,1]
            t = (t - MEAN) / STD                              # then pretrained normalization
            batch.append(t)
            raw = int(lab.item())
            meta.append((vid, raw, label_map[raw], i))
            if batch and (len(batch) == args.batch_size or i == n - 1):
                x = torch.stack(batch).to(device)
                feats.append(model(x).cpu().numpy())
                batch = []
            if (i+1) % 100 == 0: print(f"{i+1}/{n}")

    X = np.concatenate(feats)
    y = np.array([m[2] for m in meta])
    tag = f"{args.degradation}_sev{args.severity}"
    np.save(os.path.join(args.out, f"X_{tag}.npy"), X)
    np.save(os.path.join(args.out, f"y_{tag}.npy"), y)
    pd.DataFrame(meta, columns=["video_id","raw_verb","label","idx"]).to_csv(
        os.path.join(args.out, f"meta_{tag}.csv"), index=False)
    print(f"saved X_{tag}.npy shape={X.shape}")

if __name__ == "__main__":
    main()
