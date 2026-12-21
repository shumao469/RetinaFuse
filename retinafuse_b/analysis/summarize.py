"""Paired source-level estimates from the four completed arms' saved predictions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from paired_metrics import evaluate, resampling_counts, point_interval, METRICS

ap=argparse.ArgumentParser()
ap.add_argument('--output', type=Path, required=True)
args=ap.parse_args()
root=Path(__file__).resolve().parents[1]
models={'RetinaFuse-B':'Matched-RetinaFuse','Frame-only':'Matched-frame',
        'Equal-fusion':'Equal-softmax','Global-weight-fusion':'Global-softmax'}
series={}; reference=None
for label,model in models.items():
    rows=[]
    for fold in range(1,6):
        for seed in (42,1042,2042):
            p=root/'runs'/f'fold{fold}_{model}_v2_seed{seed}'/'predictions.csv'
            d=pd.read_csv(p); assert len(d)==24 and d.animal_id.is_unique
            d['seed']=seed; rows.append(d)
    d=pd.concat(rows,ignore_index=True)
    for col in ('label','source_family','outer_fold'):
        assert d.groupby('animal_id')[col].nunique().eq(1).all()
    assert d.groupby('animal_id').seed.nunique().eq(3).all()
    q=d.groupby('animal_id',sort=True).agg(label=('label','first'), source_family=('source_family','first'),
        outer_fold=('outer_fold','first'), probability=('probability','mean'), threshold=('threshold','mean')).reset_index()
    assert len(q)==120 and q.source_family.nunique()==120
    identity=q[['animal_id','source_family','outer_fold','label']]
    if reference is None: reference=identity
    else: assert reference.equals(identity)
    series[label]=q
y=reference.label.to_numpy(); counts=resampling_counts(y)
values={k:evaluate(y,v.probability.to_numpy(),counts) for k,v in series.items()}
rows=[]
for label,mat in values.items():
    for metric,(est,lo,hi) in zip(METRICS,point_interval(mat)):
        rows.append(dict(model=label,reference='',metric=metric,estimate=est,ci_low=lo,ci_high=hi))
    if label!='RetinaFuse-B':
        for metric,(est,lo,hi) in zip(METRICS,point_interval(values['RetinaFuse-B']-mat)):
            rows.append(dict(model='RetinaFuse-B',reference=label,metric=metric,estimate=est,ci_low=lo,ci_high=hi))
args.output.parent.mkdir(parents=True,exist_ok=True)
pd.DataFrame(rows).to_csv(args.output,index=False)
