import os, json, argparse
import numpy as np
import torch

def metrics(y_true, y_pred, k):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    top1 = (y_true == y_pred).mean()
    rec, f1 = [], []
    for c in range(k):
        tp = ((y_pred==c)&(y_true==c)).sum(); fn = ((y_pred!=c)&(y_true==c)).sum(); fp = ((y_pred==c)&(y_true!=c)).sum()
        r = tp/(tp+fn) if tp+fn else 0.0; p = tp/(tp+fp) if tp+fp else 0.0
        rec.append(r); f1.append(2*p*r/(p+r) if p+r else 0.0)
    return top1, float(np.mean(rec)), float(np.mean(f1))

def standardize(Xtr, X):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return (Xtr-mu)/sd, (X-mu)/sd

def train_head(X, y, idx, k, epochs=60, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    Xt = torch.tensor(X[idx], dtype=torch.float32); yt = torch.tensor(y[idx], dtype=torch.long)
    head = torch.nn.Linear(X.shape[1], k)
    opt = torch.optim.Adam(head.parameters(), lr=lr); lossf = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        opt.zero_grad(); loss = lossf(head(Xt), yt); loss.backward(); opt.step()
    return head.eval()

def predict(head, X):
    with torch.no_grad():
        return head(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="cached_features/dryrun")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    d = args.dir
    k = len(json.load(open(f"{d}/label_map.json")))
    Xc = np.load(f"{d}/X_clean_sev2.npy"); y = np.load(f"{d}/y_clean_sev2.npy")
    Xt = np.load(f"{d}/X_temporal_sev2.npy"); Xs = np.load(f"{d}/X_spatial_sev2.npy")

    rng = np.random.RandomState(args.seed)
    idx = rng.permutation(len(y)); ntr = int(0.8*len(y))
    tr, va = idx[:ntr], idx[ntr:]

    # Head A: trained on CLEAN, evaluated on all conditions (same val clips -> paired)
    Xtr_s, _ = standardize(Xc[tr], Xc[tr])
    headA = train_head(Xtr_s, y, np.arange(ntr), k, seed=args.seed)
    print(f"{'condition':10s} {'Top-1':>7s} {'BalAcc':>7s} {'MacroF1':>7s}")
    for name, X in [("clean",Xc), ("temporal",Xt), ("spatial",Xs)]:
        _, Xv_s = standardize(Xc[tr], X[va])
        t1, ba, f1 = metrics(y[va], predict(headA, Xv_s), k)
        print(f"{name:10s} {t1:7.3f} {ba:7.3f} {f1:7.3f}")

    # Head B: robustness-training baseline (trained on temporal, eval on temporal)
    Xtr_s, _ = standardize(Xt[tr], Xt[tr])
    headB = train_head(Xtr_s, y, np.arange(ntr), k, seed=args.seed)
    _, Xv_s = standardize(Xt[tr], Xt[va])
    t1, ba, f1 = metrics(y[va], predict(headB, Xv_s), k)
    print(f"{'robust-B':10s} {t1:7.3f} {ba:7.3f} {f1:7.3f}  (trained+eval on temporal)")

if __name__ == "__main__":
    main()
