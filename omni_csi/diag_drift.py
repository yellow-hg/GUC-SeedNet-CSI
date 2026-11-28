# -*- coding: utf-8 -*-
"""诊断：源域/目标域特征漂移的几种度量，用于校准漂移门。"""
from __future__ import annotations
import sys, os
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"F:\newwork")
from omni_csi.data import load_corpus, make_input
from omni_csi.model import OmniCSI
from omni_csi.tta import SourceReference, frechet_score

CK = r"F:\newwork\results\indomain_v2\ckpt.pt"
ck = torch.load(CK, map_location="cpu", weights_only=False)
args = ck["args"]
model = OmniCSI(width=args["width"], n_domains=len(ck["names"]["train"]) if args["dann"] else 0)
model.load_state_dict(ck["state_dict"]); model.eval()
dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev)
ref = SourceReference.from_checkpoint(ck).to(dev)
P = F.normalize(ref.prototypes, dim=1)

@torch.no_grad()
def emb(corpus, segs, maxw=8):
    seg2idx = corpus.seg_to_idx(); idx=[]
    for s in segs:
        ids=seg2idx[s]
        if len(ids)>maxw:
            ids=[ids[i] for i in np.linspace(0,len(ids)-1,maxw).astype(int)]
        idx.extend(ids)
    Z=[]
    for j in range(0,len(idx),512):
        ii=np.asarray(idx[j:j+512])
        x=make_input(corpus.X[ii], corpus.k_real, train=False).to(dev)
        Z.append(model(x)["embed"].cpu())
    return torch.cat(Z) if Z else torch.zeros(0,128)

def mmd_linear(a,b):
    return float(((a.mean(0)-b.mean(0))**2).sum())

def mmd_rbf(a,b, n=600, seed=0):
    rng=np.random.default_rng(seed)
    if len(a)>n: a=a[torch.as_tensor(rng.choice(len(a),n,replace=False))]
    if len(b)>n: b=b[torch.as_tensor(rng.choice(len(b),n,replace=False))]
    d2=torch.cdist(a,b)**2
    med=torch.median(d2).clamp(min=1e-6)
    k=lambda x,y: torch.exp(-(x**2).sum(-1)[:,None]/med - (y**2).sum(-1)[None,:]/med + 2*x@y.t()/med)
    # simpler: use pairwise via cdist
    kaa=torch.exp(-torch.cdist(a,a)**2/med)
    kbb=torch.exp(-torch.cdist(b,b)**2/med)
    kab=torch.exp(-torch.cdist(a,b)**2/med)
    return float(kaa.mean()+kbb.mean()-2*kab.mean())

def proto_stats(z, logits, allow):
    p=F.softmax(logits.masked_fill(~allow, -1e4), dim=1)
    conf=p.max(1).values
    ent=-(p*torch.log(p+1e-9)).sum(1)
    zn=F.normalize(z,dim=1)
    cos=zn@P.cpu().t()
    nearest=cos.max(1).values
    pred=cos.argmax(1)
    pred_cos=cos.gather(1,pred[:,None]).squeeze(1)
    return float(conf.mean()), float(ent.mean()), float((1-pred_cos).mean()), float((1-nearest).mean())

# source embeddings: training split
src=[]
for name in ck["names"]["train"]:
    c=load_corpus(name); tr=ck["splits"][name][0]
    src.append(emb(c,tr))
S=torch.cat(src); mu=S.mean(0); sd=S.std(0, unbiased=False)+1e-6
print("source n",len(S),"mu norm",float(mu.norm()),"sd mean",float(sd.mean()))
print("="*100)
for name in ["sw","espfi","losnlos","3do"]:
    c=load_corpus(name); te=ck["splits"][name][2]
    T=emb(c,te)
    allow=torch.zeros(10,dtype=torch.bool)
    from omni_csi.ontology import DATASETS, CLASSES
    allow[[CLASSES.index(x) for x in DATASETS[name]["classes"]]]=True
    # logits require another pass? recompute quickly
    idx=[]; seg2=c.seg_to_idx()
    for s in te:
        idx.extend(seg2[s][:8])
    L=[]
    with torch.no_grad():
        for j in range(0,len(idx),512):
            ii=np.asarray(idx[j:j+512]); x=make_input(c.X[ii],c.k_real,train=False).to(dev)
            L.append(model(x)["logits"].cpu())
    L=torch.cat(L)
    conf,ent,pd,nd=proto_stats(T,L,allow)
    print(f"{name:8s} n={len(T):5d} frechet={float(frechet_score(T,mu,sd)):7.2f} "
          f"mmd_lin={mmd_linear(T,S):7.4f} mmd_rbf={mmd_rbf(T,S):7.4f} "
          f"conf={conf:.3f} ent={ent:.3f} proto_dist={pd:.3f} nearest={nd:.3f}")
