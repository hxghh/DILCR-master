"""Read original checkpoints without opening any original file for writing."""
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from model import PairedModel, mask
from train import infer
from evaluate import score


def load(folder, ids, xs):
    cfg = json.loads((folder/'config.json').read_text())
    with np.load(folder/'prediction.npz') as saved:
        if not np.array_equal(ids,saved['ids']):
            raise ValueError(f'Cell ID mismatch: {folder}')
        ref = saved['pred']
    net = PairedModel(cfg['dims'],cfg['k'])
    net.load_state_dict(torch.load(folder/'joint.pt',map_location='cpu',weights_only=True))
    z,q = infer(net,xs,cfg['batch'])
    if not np.array_equal(ref,q.argmax(1).numpy()):
        raise ValueError(f'Clean predictions differ on CPU: {folder}. Check device and inputs.')
    return net,cfg,ref,z


def compare(folder,ds,seed,reps):
    src = ROOT/'data'/'processed'/ds
    with np.load(src/'features.npz') as data:
        xs = [torch.from_numpy(data[v]) for v in ('rna','adt')]
        ids = data['ids']
    labels = pd.read_csv(src/'labels.csv',index_col='Barcode')['trueType']
    if not labels.index.is_unique or set(ids)!=set(labels.index):
        raise ValueError('Invalid labels')
    y = labels.loc[ids].to_numpy()
    nets = {}
    for group in ['B0','B1','B2','B3','B4']:
        base = folder if group=='B4' else ROOT/'results'/'main'
        nets[group] = load(base/ds/group/f'seed_{seed}',ids,xs)
    b1,b4 = nets['B1'][1],nets['B4'][1]
    for key in ['dataset','seed','k','batch','pre','epochs','refresh','lr','clu','actual_rate','dims','n']:
        if b1[key]!=b4[key]:
            raise ValueError(f'Incompatible B1 and B4: {key}')
    # Fit each PCA, scale and clustering center only once on clean features.
    transforms,pcs = [],[]
    for x in xs:
        pca = PCA(n_components=min(30,x.shape[1],len(x)-1),random_state=seed)
        z = pca.fit_transform(x.numpy())
        scale = max(np.linalg.norm(z),1e-8)
        transforms.append((pca,scale))
        pcs.append(z/scale)
    baselines = {}
    for name,z in [('RNA_PCA',pcs[0]),('Joint_PCA',np.concatenate(pcs,axis=1))]:
        km = KMeans(n_clusters=b1['k'],n_init=20,random_state=seed).fit(z)
        baselines[name] = km
    rows = []
    for percent in [0,10,20,30,40]:
        for repeat in range(reps if percent else 1):
            gen = torch.Generator().manual_seed(50000+100*seed+percent+100000*repeat)
            noisy = [mask(x,percent/100,gen) for x in xs]
            fractions = [float((v!=x).sum())/float((x!=0).sum()) for x,v in zip(xs,noisy)]
            def record(group,pred,ref,shift):
                rows.append(dict(dataset=ds,seed=seed,group=group,rate=percent/100,
                    repeat=repeat,rna_mask=fractions[0],adt_mask=fractions[1],
                    changed=int((pred!=ref).sum()),embedding_shift=shift,**score(y,pred)))
            for group,(net,cfg,ref,z0) in nets.items():
                if percent:
                    z,q = infer(net,noisy,cfg['batch'])
                    record(group,q.argmax(1).numpy(),ref,float((z-z0).norm(dim=1).mean()))
                else:
                    record(group,ref,ref,0.)
            views = [p.transform(x.numpy())/s for x,(p,s) in zip(noisy,transforms)] if percent else pcs
            for group,km in baselines.items():
                count = 1 if group=='RNA_PCA' else 2
                v = np.concatenate(views[:count],axis=1)
                delta = v-np.concatenate(pcs[:count],axis=1)
                pred = km.predict(v) if percent else km.labels_
                record(group,pred,km.labels_,np.linalg.norm(delta,axis=1).mean())
    return rows


def main(a):
    if not a.tag.isidentifier() or a.reps<1:
        raise ValueError('Invalid tag or repetitions')
    folder = HERE/'results'/a.tag
    rows = []
    for ds in (['InHouse'] if a.pilot else ['InHouse','10X10k']):
        for seed in range(1 if a.pilot else 5):
            print('Comparing',ds,seed,flush=True)
            rows.extend(compare(folder,ds,seed,a.reps))
    out = folder/('pilot_report' if a.pilot else 'report')
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/'metrics.csv',index=False)
    metrics = ['ARI','NMI','AMI','ACC','macro_recall','occupied','changed']
    # Average repeated masks first. Independent training seeds are the units of comparison.
    avg = df.groupby(['dataset','seed','rate','group'])[metrics].mean()
    avg.to_csv(out/'seed_means.csv')
    avg.groupby(level=['dataset','group','rate']).agg(['mean','std','count']).to_csv(out/'summary.csv')
    diffs = []
    for group in ['B1','B0','B3','Joint_PCA']:
        delta = avg.xs('B4',level='group')-avg.xs(group,level='group')
        diffs.append(delta.assign(comparison='B4-'+group))
    pd.concat(diffs).to_csv(out/'paired_deltas.csv')
    print(avg.groupby(level=['dataset','group','rate']).ARI.mean().unstack().round(4))
    print(out)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tag',default='main')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--reps',type=int,default=3)
    with threadpool_limits(limits=1,user_api='blas'):
        main(p.parse_args())
