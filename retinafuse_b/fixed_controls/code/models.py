"""Frame-anchored fusion, with identical random-number consumption across four arms."""
import torch
from torch import nn
import importlib.util
from common import ROOT,CFG
spec=importlib.util.spec_from_file_location('company',(ROOT/'vendor/train_fusion.py'))
company=importlib.util.module_from_spec(spec)
spec.loader.exec_module(company)
class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in ('Global-softmax','Equal-softmax')
        self.name=name
        # Shared initialization order reproduces RetinaFuse. Only active paths receive gradients.
        self.frame=company.EventFrameBranch()
        self.stats=company.StatBranch()
        self.gate=company.AdaptiveFusion(256,2)
        self.head=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Dropout(.55),nn.Linear(128,2))
        self.gain=nn.Parameter(torch.zeros(2))
        self.last=None
    def forward(self,x,s,intervention=None):
        hf=self.frame(x)
        hs=self.stats(s)
        original=self.gate.gate(torch.ones_like(torch.cat([hf,hs],1))).softmax(1)
        if self.name=='Equal-softmax':original=torch.full_like(original,.5)
        # Compute a frame-only probe with classifier dropout off, without propagating its gradient.
        with torch.no_grad():
            p=self.head[3](self.head[1](self.head[0](hf))).softmax(1)[:,1:2]
            u=4*p*(1-p)
        if self.name=='Matched-frame':
            z=hf
            coef=torch.zeros_like(p)
        elif self.name in ('Global-softmax','Equal-softmax'):
            z=original[:,0:1]*hf+original[:,1:2]*hs
            coef=original[:,1:2]
        else:
            # Equal starting coefficients. Learn an intercept and, only in adaptive, a slope.
            v=2*u-1 if self.name=='Residual-adaptive' else torch.zeros_like(u)
            a,b=self.gain.unbind()
            coef=CFG['residual_cap']*torch.sigmoid(a+b*v)
            if intervention=='intercept':coef=CFG['residual_cap']*torch.sigmoid(a).expand_as(p)
            if intervention=='off':coef=torch.zeros_like(p)
            mag=hf.detach().norm(dim=1,keepdim=True)
            residual=coef*mag*nn.functional.normalize(hs,dim=1,eps=1e-8)
            z=hf+residual
        self.last=torch.cat([p,coef,(z-hf).detach().norm(dim=1,keepdim=True)/hf.detach().norm(dim=1,keepdim=True).clamp_min(1e-8)],1).detach()
        return self.head(z)
    def optimizer(self):
        return torch.optim.AdamW([dict(params=[p for n,p in self.named_parameters() if n!='gain']),
                                  dict(params=[self.gain],lr=CFG['gain_lr'],weight_decay=0.)],
                                 lr=CFG['learning_rate'],weight_decay=CFG['weight_decay'])
