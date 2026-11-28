# -*- coding: utf-8 -*-
"""诊断：recenter 前后的置信度与准确率，判断能否用无标签置信度做门控。"""
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, r"F:\newwork")
from omni_csi.data import load_corpus, make_input
from omni_csi.model import OmniCSI
from omni_csi.tta import SourceReference
from omni_csi.ontology import DATASETS, CLASSES

ck=torch.load(r"F:\newwork\results\indomain_v2\ckpt.pt",map_location="cpu",weights_only=False)
a=ck["args"]; names=ck["names"]["train"]
dev="cuda"; m=OmniCSI(width=a["width"],n_domains=len(names) if a["dann"] else 0)
m.load_state_dict(ck["state_dict"]); m.to(dev).eval()
ref=SourceReference.from_checkpoint(ck).to(dev)

@torch.no_grad()
def run(name, batch_segs=64):
    c=load_corpus(name); segs=ck["splits"][name][2]; seg2=c.seg_to_idx()
    allow=[CLASSES.index(x) for x in DATASETS[name]["classes"]]
    rows=[]
    for st in range(0,len(segs),batch_segs):
        chunk=segs[st:st+batch_segs]; idx=[]; owner=[]
        for si,s in enumerate(chunk):
            ids=seg2[s]; idx.extend(ids); owner.extend([si]*len(ids))
        idx=np.asarray(idx); owner=np.asarray(owner)
        x=make_input(c.X[idx],c.k_real,train=False).to(dev)
        out=m(x); z=out["z"]; l0=out["logits"]
        mu_t=z.mean(0,keepdim=True); sd_t=z.std(0,unbiased=False,keepdim=True)+1e-6
        z2=(z-mu_t)/sd_t*ref.sd+ref.mu
        l2=m.head(z2)
        mask=torch.zeros(10,dtype=torch.bool,device=dev); mask[allow]=True
        for tag,l in (("orig",l0),("rec",l2)):
            p=F.softmax(l.masked_fill(~mask,-1e4),dim=1)
            conf=p.max(1).values.cpu().numpy()
            pred=p.argmax(1).cpu().numpy()
            zz=z if tag=="orig" else z2
            zn=F.normalize(zz,dim=1)
            cos=zn@F.normalize(ref.prototypes,dim=1).t()
            pdist=(1-cos.max(1).values).cpu().numpy()
            # 段级
            for si in range(len(chunk)):
                mm=owner==si
                rows.append((tag,chunk[si],conf[mm].mean(),pred[mm],pdist[mm].mean()))
    return rows

for name in ["sw","espfi","losnlos","3do"]:
    rows=run(name)
    # aggregate per tag: window conf, segment acc
    out={}
    for tag in ("orig","rec"):
        sub=[r for r in rows if r[0]==tag]
        # majority vote per segment
        segs={}
        for _,s,c,p,d in sub:
            segs.setdefault(s,[]).append(p)
        # need labels
        c=load_corpus(name); lab=c.seg_label()
        pred_seg={s:np.bincount(np.concatenate(v),minlength=10).argmax() for s,v in segs.items()}
        y=np.array([lab[s] for s in pred_seg]); yh=np.array([pred_seg[s] for s in pred_seg])
        out[tag]=(np.mean([r[2] for r in sub]), float((y==yh).mean()), np.mean([r[4] for r in sub]))
    print(f"{name:8s} orig(conf={out['orig'][0]:.3f},acc={out['orig'][1]:.3f},pdist={out['orig'][2]:.3f}) "
          f"rec(conf={out['rec'][0]:.3f},acc={out['rec'][1]:.3f},pdist={out['rec'][2]:.3f})")
