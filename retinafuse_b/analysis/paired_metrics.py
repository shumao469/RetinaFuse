import numpy as np
BOOT_N, BOOT_SEED = 5000, 20261211
METRICS = ["AUROC", "AP", "Brier", "Brier_Healthy", "Brier_MCAO"]

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def resampling_counts(y,B=BOOT_N,seed=BOOT_SEED):
    """Row zero is the original sample. Each subsequent row is shared by all models."""
    rng = np.random.default_rng(seed)
    w = np.zeros((B+1,len(y)),dtype=np.int16)
    w[0] = 1
    neg,pos = np.flatnonzero(y==0),np.flatnonzero(y==1)
    require(len(neg)>0 and len(pos)>0,'Both labels required')
    draws = np.stack([np.r_[rng.choice(neg,len(neg)),rng.choice(pos,len(pos))] for _ in range(B)])
    idx = (draws+np.arange(B)[:,None]*len(y)).ravel()
    w[1:] = np.bincount(idx,minlength=B*len(y)).reshape(B,len(y))
    for ids in (neg,pos):
        n = len(ids)
        require((w[:,ids].sum(1)==n).all(),'Bootstrap class composition changed')
    return w

def evaluate(y,p,counts=None):
    """Weighted empirical AUROC with half credit for ties, stepwise AP, and Brier errors.
    Each original source appears once with an integer bootstrap multiplicity. Tied scores
    are reduced to a single threshold before computing either rank metric.
    """
    if counts is None:
        counts = np.ones((1,len(y)),dtype=np.int16)
    idx = np.argsort(-p,kind='stable')
    starts = np.r_[0,1+np.flatnonzero(np.diff(p[idx])!=0)]
    ys = y[idx]
    err = (p[idx]-ys)**2
    outputs = []
    for start in range(0,len(counts),512):
        w = counts[start:start+512,idx].astype(np.float64,copy=False)
        pos = np.add.reduceat(w*ys,starts,axis=1)
        neg = np.add.reduceat(w*(1-ys),starts,axis=1)
        tp,fp = pos.cumsum(1),neg.cumsum(1)
        npos,nneg = tp[:,-1],fp[:,-1]
        auc = (neg*(tp-0.5*pos)).sum(1)/(npos*nneg)
        ap = (pos*tp/np.maximum(1,tp+fp)).sum(1)/npos
        err1 = (w*(err*ys)).sum(1)
        err0 = (w*(err*(1-ys))).sum(1)
        outputs.append(np.stack([auc,ap,(err1+err0)/(npos+nneg),err0/nneg,err1/npos],1))
    return np.concatenate(outputs,0)

def point_interval(arr):
    lo,hi = np.quantile(arr[1:],(0.025,0.975),axis=0)
    return list(zip(arr[0],lo,hi))
