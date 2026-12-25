"""Evaluate saved runs without choosing checkpoints from labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, adjusted_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment
from model import mask, PairedModel
from train import infer, ROOT


def score(y,pred):
    cm = contingency_matrix(y,pred)
    i,j = linear_sum_assignment(-cm)
    recall = np.zeros(len(cm))
    recall[i] = cm[i,j]/cm.sum(1)[i]
    return dict(ARI=adjusted_rand_score(y,pred),NMI=normalized_mutual_info_score(y,pred),
                AMI=adjusted_mutual_info_score(y,pred),ACC=cm[i,j].sum()/len(y),
                macro_recall=recall.mean(),occupied=len(np.unique(pred)),
                **{'recall_'+c:r for c,r in zip(np.unique(y),recall)})


def evaluate(tag,robust):
    base = ROOT/'results'/tag
    rows = []
    seen = set()
    for file in sorted(base.glob('*/*/seed_*/prediction.npz')):
        out = file.parent
        cfg = json.loads((out/'config.json').read_text())
        name,seed,k = cfg['dataset'],cfg['seed'],cfg['k']
        source = ROOT/'data'/'processed'/name
        labels = pd.read_csv(source/'labels.csv',index_col='Barcode')['trueType']
        saved = np.load(file)
        ids = saved['ids']
        x = np.load(source/'features.npz')
        if not np.array_equal(ids,x['ids']) or set(labels.index)!=set(ids):
            raise ValueError('Mismatched cohort')
        y = labels.loc[ids].to_numpy()
        xs = [torch.from_numpy(x[v]) for v in ('rna','adt')]
        def record(group,rate,pred):
            rows.append(dict(dataset=name,group=group,seed=seed,rate=rate,**score(y,pred)))
        record(cfg['group'],0,saved['pred'])
        pd.DataFrame(dict(Barcode=ids,cluster=saved['pred'],confidence=saved['q'].max(1),
                          reference=y)).to_csv(out/'cells.csv',index=False)
        if (name,seed) not in seen:
            seen.add((name,seed))
            pcs = []
            for v in xs:
                z = PCA(n_components=min(30,v.shape[1],len(v)-1),random_state=seed).fit_transform(v.numpy())
                pcs.append(z/max(np.linalg.norm(z),1e-8))
            for group,z in [('RNA_PCA',pcs[0]),('Joint_PCA',np.concatenate(pcs,axis=1))]:
                record(group,0,KMeans(n_clusters=k,n_init=20,random_state=seed).fit_predict(z))
        if robust:
            net = PairedModel(cfg['dims'],k)
            net.load_state_dict(torch.load(out/'joint.pt',map_location='cpu',weights_only=True))
            for percent in [10,20,30,40]:
                gen = torch.Generator().manual_seed(50000+100*seed+percent)
                noisy = [mask(v,percent/100,gen) for v in xs]
                _,q = infer(net,noisy,cfg['batch'])
                record(cfg['group'],percent/100,q.argmax(1).numpy())
    if not rows:
        raise FileNotFoundError(f'No completed runs under {base}')
    df = pd.DataFrame(rows)
    df.to_csv(base/'metrics.csv',index=False)
    metrics = ['ARI','NMI','AMI','ACC','macro_recall']
    df.groupby(['dataset','group','rate'])[metrics].agg(['mean','std','count']).to_csv(base/'summary.csv')
    print(df.loc[df.rate==0].groupby(['dataset','group'])[metrics].mean())
    clean = df[df.rate==0].set_index(['dataset','seed','group'])[metrics]
    diffs = []
    for hi,lo in [('B1','B0'),('B2','B0'),('B3','B1'),('B3','B2'),('B3','B0')]:
        if {hi,lo} <= set(df.group):
            d = clean.xs(hi,level='group')-clean.xs(lo,level='group')
            diffs.append(d.assign(comparison=hi+'-'+lo))
    if diffs:
        pd.concat(diffs).to_csv(base/'paired_deltas.csv')
    if robust:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        for name,part in df[df.group.isin(['B0','B1','B2','B3'])].groupby('dataset'):
            fig,axes = plt.subplots(1,2,figsize=(10,4))
            for ax,key in zip(axes,['ARI','NMI']):
                part.pivot_table(index='rate',columns='group',values=key).plot(ax=ax,marker='o')
                ax.set(xlabel='Additional masking rate',ylabel=key,title=name)
            fig.tight_layout()
            fig.savefig(base/f'{name}_robustness.pdf')
            plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tag',default='main')
    p.add_argument('--robust',action='store_true')
    args = p.parse_args()
    evaluate(args.tag,args.robust)
