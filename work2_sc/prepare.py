"""Build fixed annotated cohorts. Do not pass class identities to train.py."""
import gzip
import json
import tarfile
from pathlib import Path
import pandas as pd
import numpy as np

DATA = Path(__file__).resolve().parent/'data'
RAW = DATA/'raw'


def read_views(name):
    if name=='InHouse':
        with tarfile.open(RAW/'GSE148665_RAW.tar') as archive:
            frames = []
            for file in ['GSM4476363_RNA_raw.csv.gz','GSM4476364_ADT_raw.csv.gz']:
                with gzip.GzipFile(fileobj=archive.extractfile(file)) as f:
                    frames.append(pd.read_csv(f,index_col=0).T)
            return frames
    return [pd.read_csv(RAW/file,index_col=0).T for file in ['RNA500.csv','Protein.csv']]


def prepare(name):
    r,a = read_views(name)
    lab = pd.read_csv(RAW/f'truth_{name}.csv',index_col='Barcode')['trueType']
    for idx in (lab.index,r.index,a.index):
        if not idx.is_unique or set(idx)!=set(lab.index):
            raise ValueError('Barcode mismatch or duplicate')
    lab = lab[lab.notna() & lab.str.strip().str.lower().ne('unknown')]
    r,a = r.loc[lab.index],a.loc[lab.index]
    for frame in (r,a):
        if not np.isfinite(frame.to_numpy()).all() or (frame<0).any().any():
            raise ValueError('Expected finite non-negative counts')
    ok = (r.sum(axis=1)>0)&(a.sum(axis=1)>0)
    r,a = r.loc[ok].astype('float32'),a.loc[ok].astype('float32')
    r = np.log1p(r.div(r.sum(axis=1),axis=0)*10000)
    if name=='InHouse':
        r = r.loc[:,(r>0).sum(axis=0)>=3]
        r = r.iloc[:,np.argsort(-r.var(axis=0).values,kind='stable')[:2000]]
    a = np.log1p(a)
    r,a = [v.loc[:,v.max()>v.min()] for v in (r,a)]
    keep = (r.sum(axis=1)>0)&(a.sum(axis=1)>0)
    r,a = [v.loc[keep].div(v.loc[keep].max().clip(lower=1e-8),axis=1) for v in (r,a)]
    y = lab.loc[r.index]
    folder = DATA/'processed'/name
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'features.npz',ids=np.asarray(r.index,dtype=str),
                        rna=r.to_numpy('float32'),adt=a.to_numpy('float32'),
                        genes=np.asarray(r.columns,dtype=str),proteins=np.asarray(a.columns,dtype=str))
    y.to_csv(folder/'labels.csv')
    stats = dict(known=len(lab),kept=len(y),rna=r.shape[1],adt=a.shape[1],
                 classes=y.value_counts().to_dict(),K=y.nunique())
    print(name,stats)
    (folder/'qc.json').write_text(json.dumps(stats,indent=2))
    if stats['K'] != {'InHouse':6,'10X10k':7}[name]:
        raise ValueError('Unexpected K after QC, inspect qc.json')


if __name__=='__main__':
    for dataset in ('InHouse','10X10k'):
        prepare(dataset)
