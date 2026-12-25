"""No label file is opened by this entry point."""
import argparse
import sys
import torch.nn.functional as F
import json
import random
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from model import PairedModel, mask, targets, cluster_loss

ROOT = HERE.parent


def consistency(net,clean,q_masked):
    # eval() returns (z,q), avoiding stochastic VAE samples on the teacher path.
    was_training = net.training
    try:
        net.eval()
        with torch.no_grad():
            _,q_clean = net(clean)
    finally:
        net.train(was_training)
    return F.kl_div(q_masked.clamp_min(1e-8).log(),q_clean.detach(),reduction="batchmean")



@torch.no_grad()
def infer(net, xs, batch):
    net.eval()
    pairs = [net([x[i:i+batch] for x in xs]) for i in range(0,len(xs[0]),batch)]
    return [torch.cat(v) for v in zip(*pairs)]


def run(a):
    if not (0 <= a.rate < 1 and 0 < a.floor <= 1 and
            min(a.batch,a.pre,a.epochs,a.refresh)>0):
        raise ValueError('Invalid hyperparameters')
    source = ROOT/'data'/'processed'/a.dataset
    x = np.load(source/'features.npz',allow_pickle=False)
    device = torch.device(a.device)
    xs = [torch.tensor(x[k],device=device,dtype=torch.float32) for k in ('rna','adt')]
    n = len(xs[0])
    if not 1 < a.k < n:
        raise ValueError('K must be between 2 and N-1')
    if not a.tag.isidentifier() or not 0 <= a.cons <= 10:
        raise ValueError('Invalid tag or coefficient')
    a.group = 'B4'
    out = HERE/'results'/a.tag/a.dataset/a.group/f'seed_{a.seed}'
    done = out/'prediction.npz'
    if done.exists():
        cfg = json.loads((out/'config.json').read_text())
        if any(cfg.get(key)!=value for key,value in vars(a).items()):
            raise ValueError('Changed settings: choose another tag')
        print('Skipping completed',out)
        return
    if out.exists():
        raise FileExistsError(f'Incomplete run: move {out} aside before retrying')
    out.mkdir(parents=True,exist_ok=False)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True,warn_only=True)
    shuffle = torch.Generator(device=device).manual_seed(a.seed+1000)
    masking = torch.Generator(device=device).manual_seed(a.seed+2000)
    rate = a.rate
    weighted = False
    cfg = dict(vars(a),torch_version=str(torch.__version__),actual_rate=rate,
               weighted=weighted,dims=[v.size(1) for v in xs],n=n)
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    net = PairedModel(cfg['dims'],a.k).to(device)
    log = (out/'loss.csv').open('w',encoding='utf8')
    print('phase,epoch,rec,vae,contrast,cluster,consistency,total,w_min,w_mean,w_max,occupied',file=log)
    for phase,epochs in [('pre',a.pre),('joint',a.epochs)]:
        joint = phase=='joint'
        if joint:
            z,_ = infer(net,xs,a.batch)
            with threadpool_limits(limits=1):
                km = KMeans(n_clusters=a.k,n_init=20,random_state=a.seed).fit(z.cpu().numpy())
            with torch.no_grad():
                net.centers.copy_(torch.as_tensor(km.cluster_centers_,device=device))
        opt = torch.optim.Adam(net.parameters(),lr=a.lr)
        w = torch.ones(n,device=device)
        occupied = 0
        for epoch in range(epochs):
            if joint and epoch%a.refresh==0:
                _,q0 = infer(net,xs,a.batch)
                p,w = targets(q0,weighted,a.floor)
                occupied = q0.argmax(1).unique().numel()
            net.train()
            sums = torch.zeros(6,device=device)
            for idx in torch.randperm(n,device=device,generator=shuffle).split(a.batch):
                clean = [v[idx] for v in xs]
                q,rec,vae,con = net([mask(v,rate,masking) for v in clean])
                mse = sum((r-v).square().mean() for r,v in zip(rec,clean))/2
                clu = cluster_loss(q,p[idx],w[idx]) if joint else q.new_zeros(())
                cons = consistency(net,clean,q) if joint and a.cons else q.new_zeros(())
                total = mse+0.001*vae+0.01*con+a.clu*clu+a.cons*cons
                if not torch.isfinite(total):
                    raise FloatingPointError((phase,epoch))
                opt.zero_grad(set_to_none=True)
                total.backward()
                opt.step()
                sums += torch.stack([mse,vae,con,clu,cons,total]).detach()*len(idx)
            print(phase,epoch+1,*(sums/n).tolist(),w.min().item(),w.mean().item(),
                  w.max().item(),occupied,sep=',',file=log,flush=True)
            if epoch==0 or (epoch+1)%10==0:
                print(out,phase,epoch+1,float(sums[-1]/n),flush=True)
        torch.save(net.state_dict(),out/(phase+'.pt'))
    log.close()
    z,q = infer(net,xs,a.batch)
    np.savez_compressed(out/'pending.npz',ids=x['ids'],embedding=z.cpu().numpy(),
                        q=q.cpu().numpy(),pred=q.argmax(1).cpu().numpy())
    (out/'pending.npz').replace(done)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['InHouse','10X10k'],required=True)
    p.add_argument('--k',type=int,required=True)
    p.add_argument('--tag',default='main')
    p.add_argument('--cons',type=float,default=0.05)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    for name,value in dict(seed=0,pre=50,epochs=100,batch=128,refresh=5,lr=0.001,
                           rate=0.2,floor=0.1,clu=0.1).items():
        p.add_argument('--'+name,type=type(value),default=value)
    run(p.parse_args())
