"""Two paired views. The transformer attends across modalities within each cell."""
import torch
from torch import nn
import torch.nn.functional as F


def mask(x, rate, gen):
    if rate == 0:
        return x
    drop = (torch.rand(x.shape, generator=gen, device=x.device) < rate) & (x != 0)
    y = x.masked_fill(drop, 0)
    # Keep one randomly selected observation if a row was entirely masked.
    empty = (y == 0).all(1)
    if empty.any():
        rows = x[empty]
        keep = torch.multinomial((rows != 0).float(), 1, generator=gen)
        y[empty] = torch.zeros_like(rows).scatter(1, keep, rows.gather(1, keep))
    return y


class PairedModel(nn.Module):
    def __init__(self, dims, k, d=64):
        super().__init__()
        self.enc = nn.ModuleList(nn.Sequential(nn.Linear(n,256),nn.GELU(),
            nn.Linear(256,128),nn.GELU()) for n in dims)
        self.common = nn.ModuleList(nn.Linear(128,d) for _ in dims)
        self.private = nn.ModuleList(nn.Sequential(nn.Linear(128,d),nn.GELU()) for _ in dims)
        self.stats = nn.ModuleList(nn.Linear(d,2*d) for _ in dims)
        self.attn = nn.TransformerEncoderLayer(d,1,256,dropout=0.,batch_first=True)
        self.project = nn.Sequential(nn.Linear(2*d,2*d),nn.GELU(),nn.Linear(2*d,2*d))
        self.dec = nn.ModuleList(nn.Sequential(nn.Linear(3*d,128),nn.GELU(),
            nn.Linear(128,256),nn.GELU(),nn.Linear(256,n),nn.Sigmoid()) for n in dims)
        self.centers = nn.Parameter(torch.zeros(k,2*d))

    def forward(self, xs):
        h = [net(x) for net,x in zip(self.enc,xs)]
        c = [net(x) for net,x in zip(self.common,h)]
        s = [net(x) for net,x in zip(self.private,h)]
        z = self.project(self.attn(torch.stack(c,1)).flatten(1))
        q = (-torch.log1p((z[:,None]-self.centers).square().sum(-1))).softmax(1)
        if not self.training:
            return z,q
        rec,vae,con = [],[],[]
        for i in range(2):
            mu,lv = self.stats[i](s[i]).chunk(2,dim=1)
            lv = lv.clamp(-12,10)
            sample = mu + torch.randn_like(mu)*(lv/2).exp()
            rec.append(self.dec[i](torch.cat([sample,z],1)))
            vae.append(0.5*(lv.exp()+mu.square()-1-lv).mean())
            logits = torch.stack([F.cosine_similarity(c[i],v) for v in
                                  (c[1-i],s[0],s[1])],1)/0.5
            con.append(-logits.log_softmax(1)[:,0].mean())
        return q,rec,sum(vae)/2,sum(con)/2


@torch.no_grad()
def targets(q, weighted, floor):
    u = q.square()/q.sum(0).clamp_min(1e-8)
    p = u/u.sum(1,keepdim=True).clamp_min(1e-8)
    confidence = q.max(1).values
    w = floor+(1-floor)*confidence if weighted else torch.ones_like(confidence)
    return p,w


def cluster_loss(q,p,w):
    kl = F.kl_div(q.clamp_min(1e-8).log(),p,reduction='none').sum(1)
    return (kl*w).sum()/w.sum().clamp_min(1e-8)
