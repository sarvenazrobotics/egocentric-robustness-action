import json, argparse
import numpy as np, pandas as pd, torch

CONDS = ["clean_sev2","temporal_sev1","temporal_sev2","temporal_sev3",
         "spatial_sev1","spatial_sev2","spatial_sev3"]

def load(dirpath, cachedir, lm):
    meta = pd.read_csv(f"{cachedir}/meta.csv")
    y = np.array([lm[int(v)] for v in meta.raw_verb])
    X = {c: np.load(f"{dirpath}/X_{c}.npy") for c in CONDS}
    return X, y

def metrics(y, p, k):
    y=np.asarray(y); p=np.asarray(p)
    top1=(y==p).mean()
    recs,f1s=[],[]
    for c in range(k):
        tp=((p==c)&(y==c)).sum(); fn=((p!=c)&(y==c)).sum(); fp=((p==c)&(y!=c)).sum()
        if tp+fn>0: recs.append(tp/(tp+fn))
        pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn) if tp+fn else 0
        f1s.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return top1, float(np.mean(recs)), float(np.mean(f1s))

def train_head(X, y, k, seed, epochs=100, lr=1e-2):
    torch.manual_seed(seed)
    Xt=torch.tensor(X,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.long)
    head=torch.nn.Linear(X.shape[1],k)
    opt=torch.optim.Adam(head.parameters(),lr=lr); lf=torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        opt.zero_grad(); lf(head(Xt),yt).backward(); opt.step()
    return head.eval()

def pred(head,X):
    with torch.no_grad():
        return head(torch.tensor(X,dtype=torch.float32)).argmax(1).numpy()

def boot_ci(y, preds_per_seed, k, B=1000, seed=0):
    rng=np.random.RandomState(seed); n=len(y); vals=[]
    for _ in range(B):
        idx=rng.randint(0,n,n)
        vals.append(np.mean([metrics(y[idx],p[idx],k)[0] for p in preds_per_seed]))
    return np.percentile(vals,[2.5,97.5])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--train",default="cached_features/train")
    ap.add_argument("--val",default="cached_features/val")
    ap.add_argument("--train-cache",default="cached_pixels/train")
    ap.add_argument("--val-cache",default="cached_pixels/val")
    ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    ap.add_argument("--boot",type=int,default=1000)
    a=ap.parse_args()
    lm={int(k):v for k,v in json.load(open(f"{a.train}/label_map.json")).items()}
    k=len(lm)
    Xtr,ytr=load(a.train,a.train_cache,lm); Xva,yva=load(a.val,a.val_cache,lm)
    mu,sd=Xtr["clean_sev2"].mean(0),Xtr["clean_sev2"].std(0)+1e-6
    std=lambda X:(X-mu)/sd
    aug=np.concatenate([std(Xtr[c]) for c in ["clean_sev2","temporal_sev2","spatial_sev2"]])
    aug_y=np.concatenate([ytr]*3)

    preds={}  # preds[method][cond] = list over seeds of per-clip pred
    for s in a.seeds:
        hA=train_head(std(Xtr["clean_sev2"]),ytr,k,s)
        hB=train_head(aug,aug_y,k,s)
        for c in CONDS:
            Xv=Xva[c]
            preds.setdefault("A_clean",{}).setdefault(c,[]).append(pred(hA,std(Xv)))
            preds.setdefault("B_robust",{}).setdefault(c,[]).append(pred(hB,std(Xv)))
            # transductive test-time alignment (uses unlabeled val stats) - clearly labeled
            m2,s2=Xv.mean(0),Xv.std(0)+1e-6
            preds.setdefault("A_tta",{}).setdefault(c,[]).append(pred(hA,(Xv-m2)/s2))

    print(f"{'cond':14s} {'A Top1[95%CI]':>20s} {'A BalAcc':>8s} {'A F1':>6s} {'relDrop':>8s} {'B Top1':>7s} {'B-A paired[CI]':>20s}")
    cleanA=np.mean([metrics(yva,p,k)[0] for p in preds["A_clean"]["clean_sev2"]])
    for c in CONDS:
        pa=preds["A_clean"][c]; pb=preds["B_robust"][c]
        t1,ba,f1=np.mean([metrics(yva,p,k) for p in pa],axis=0)
        lo,hi=boot_ci(yva,pa,k,a.boot)
        drop=(cleanA-t1)/cleanA if cleanA>0 else 0
        tB=np.mean([metrics(yva,p,k)[0] for p in pb])
        # paired bootstrap of B-A
        rng=np.random.RandomState(0); n=len(yva); diffs=[]
        for _ in range(a.boot):
            idx=rng.randint(0,n,n)
            d=np.mean([ (pb[s][idx]==yva[idx]).mean()-(pa[s][idx]==yva[idx]).mean() for s in range(len(a.seeds))])
            diffs.append(d)
        dlo,dhi=np.percentile(diffs,[2.5,97.5])
        print(f"{c:14s} {t1:6.3f}[{lo:.3f},{hi:.3f}] {ba:8.3f} {f1:6.3f} {drop:8.1%} {tB:7.3f} {tB-t1:+.3f}[{dlo:+.3f},{dhi:+.3f}]")

if __name__=="__main__":
    main()
