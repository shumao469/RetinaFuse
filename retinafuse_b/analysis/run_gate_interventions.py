import sys,os,json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
import argparse
root=Path(__file__).resolve().parents[1]
pkg=root
ap=argparse.ArgumentParser()
ap.add_argument('--output',type=Path,required=True)
ap.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
args=ap.parse_args()
out=args.output;out.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(root/'primary/code'),str(root/'analysis')]
from models import Model
from paired_metrics import evaluate,resampling_counts,point_interval,METRICS
DEVICE=torch.device(args.device); torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
meta=pd.read_csv(root/'data/animal_manifest.csv'); rows=[]; t0=time.time()
def stable(tag,aid):return int.from_bytes(hashlib.sha256((tag+':'+aid).encode()).digest()[:8],'little')
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  while b:=f.read(4*1024*1024): h.update(b)
 return h.hexdigest()
protocol={'title':'RetinaFuse-B held-out fixed-network interventions','sources':120,'folds':5,'seeds':[42,1042,2042],'checkpoint_aggregation':'mean final-checkpoint logits, softmax per seed, then mean three-seed probabilities','normalization':'outer-training fitted scaler per seed','main_interventions':['neutralize_summary','reassign_summary_within_fold','equal_gate','repeat_temporal_mean','shuffle_time_bins','shuffle_spatial_blocks'],'temporal_strengths':[0,.25,.5,.75,1.0],'thinning_strengths':[0,.25,.5,.75,.9],'thin':'binomial independent event-count thinning with source-specific deterministic RNG; stats unchanged','H_gate_controls':['learned','frozen_clean','equal'],'uncertainty':'source-level paired class-stratified percentile bootstrap 5000 draws, random seed 20261211; conditional on fitted models','no_retraining':True,'not_proof_of_physiological_mechanism':True}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
for fold in range(1,6):
 ids=meta[meta.outer_fold==fold].animal_id.tolist(); xs=[]; raw=[]
 for aid in ids:
  with np.load(pkg/'derived_input'/f'{aid}.npz',allow_pickle=False) as z:xs.append(z['event_volume'].astype('float32'));raw.append(z['v2_stats'].astype('float32'))
 xs=np.stack(xs);raw=np.stack(raw)
 shuff=np.stack([x[np.random.default_rng(stable('shuffle_time',aid)).permutation(60)] for aid,x in zip(ids,xs)])
 spatial=[]
 for aid,x in zip(ids,xs):
  z=x.copy();order=np.random.default_rng(stable('shuffle_space',aid)).permutation(64)
  for dst,src in enumerate(order):
   dy,dx=divmod(dst,8);sy,sx=divmod(int(src),8);z[:,:,dy*8:(dy+1)*8,dx*8:(dx+1)*8]=x[:,:,sy*8:(sy+1)*8,sx*8:(sx+1)*8]
  spatial.append(z)
 spatial=np.stack(spatial); perm=np.random.default_rng(20261220+fold).permutation(len(ids)); donor=np.empty(len(ids),int);donor[perm]=np.roll(perm,1);assert all(donor!=np.arange(len(ids)))
 mean_time=xs.mean(1,keepdims=True)
 variants={'baseline':(xs,None),'neutralize_summary':(xs,'zero'),'reassign_summary_within_fold':(xs,'donor'),'repeat_temporal_mean':(np.broadcast_to(mean_time,xs.shape).copy(),None),'shuffle_time_bins':(shuff,None),'shuffle_spatial_blocks':(spatial,None)}
 for strength in [.25,.5,.75]:variants[f'temporal_{strength}']=((1-strength)*xs+strength*mean_time,None)
 for strength in [.25,.5,.75,.9]:
  v=np.stack([np.random.default_rng(stable(f'thinner_{strength}',aid)).binomial(x.astype('int64'),1-strength).astype('float32') for aid,x in zip(ids,xs)])
  variants[f'thin_{strength}']=(v,None)
 for seed in (42,1042,2042):
  run=root/'runs'/f'fold{fold}_Matched-RetinaFuse_v2_seed{seed}'; stored=pd.read_csv(run/'predictions.csv').set_index('animal_id').loc[ids]
  path=run/'final/bundle.pt';sha=digest(path); assert sha==json.loads((run/'selection_locked.json').read_text())['final_checkpoint_sha256']
  bundle=torch.load(path,map_location='cpu',weights_only=False); assert set(bundle['metadata']['fit_indices'])==set(np.flatnonzero(meta.outer_fold.ne(fold)))
  s=(raw-bundle['mean'])/(bundle['std']+1e-8); donors=s[donor];net=Model('Matched-RetinaFuse').to(DEVICE).eval(); logits={}
  with torch.no_grad():
   for state in bundle['states']:
    net.load_state_dict(state)
    for start in range(0,len(ids),8):
     stop=min(start+8,len(ids)); st=torch.tensor(s[start:stop],device=DEVICE); orig=torch.tensor(xs[start:stop],device=DEVICE)
     hf=net.frame(orig);hs=net.stats(st); clean=net.gate.gate(torch.cat([hf,hs],1)).softmax(1)
     for name,(x,stat_variant) in variants.items():
      if name=='baseline':f,d=hf,hs
      else:
       f=hf if name in ('neutralize_summary','reassign_summary_within_fold') else net.frame(torch.tensor(x[start:stop],device=DEVICE))
       d=net.stats(torch.zeros_like(st)) if stat_variant=='zero' else net.stats(torch.tensor(donors[start:stop],device=DEVICE)) if stat_variant=='donor' else hs
      learned=net.gate.gate(torch.cat([f,d],1)).softmax(1)
      modes=['learned'] if name in ('neutralize_summary','reassign_summary_within_fold','shuffle_time_bins','shuffle_spatial_blocks') else ['learned','frozen_clean','equal']
      for mode in modes:
       w=learned if mode=='learned' else clean if mode=='frozen_clean' else torch.full_like(clean,.5)
       result=net.head(w[:,0:1]*f+w[:,1:2]*d).cpu().numpy()
       logits.setdefault((name,mode),[]).append((start,result))
  # insertion order is state, start, condition; average aligned logits across states
  for (name,mode),chunks in logits.items():
   bystate=[]
   for offset in range(0,len(chunks),3):
    parts=chunks[offset:offset+3]; assert [x[0] for x in parts]==[0,8,16];bystate.append(np.concatenate([x[1] for x in parts]))
   prob=torch.tensor(np.stack(bystate).mean(0)).softmax(1)[:,1].numpy()
   if name=='baseline' and mode=='learned':
    err=float(np.max(np.abs(prob-stored.probability.to_numpy())));assert err<2e-6,(fold,seed,err)
   for j,aid in enumerate(ids):rows.append({'animal_id':aid,'source_family':str(stored.iloc[j].source_family),'label':int(stored.iloc[j].label),'fold':fold,'seed':seed,'condition':name,'gate_mode':mode,'probability':float(prob[j]),'baseline_replay_max_error':err,'checkpoint_sha256':sha})
  pd.DataFrame(rows).to_csv(out/'predictions_partial.csv',index=False)
  n=(fold-1)*3+(42,1042,2042).index(seed)+1;elapsed=time.time()-t0
  state={'completed':n,'total':15,'elapsed_seconds':round(elapsed,1),'eta_seconds':round(elapsed/n*(15-n),1),'fold':fold,'seed':seed,'baseline_max_error':err,'state':'RUNNING'}
  (out/'progress.json').write_text(json.dumps(state,indent=2));print(json.dumps(state),flush=True)
allpred=pd.DataFrame(rows);allpred.to_csv(out/'predictions_per_seed.csv',index=False)
grp=allpred.groupby(['animal_id','source_family','label','fold','condition','gate_mode'],as_index=False).agg(probability=('probability','mean'),n_seeds=('seed','nunique'));assert grp.n_seeds.eq(3).all();grp.to_csv(out/'predictions_by_source.csv',index=False)
base=grp[(grp.condition=='baseline')&(grp.gate_mode=='learned')].sort_values('animal_id');y=base.label.to_numpy();weights=resampling_counts(y);ref=evaluate(y,base.probability.to_numpy(),weights);summ=[]
def effect(a,b):
 delta=evaluate(y,a,weights)-evaluate(y,b,weights)
 return {m:dict(estimate=float(v[0]),ci_low=float(v[1]),ci_high=float(v[2])) for m,v in zip(METRICS,point_interval(delta))}
for cond in ['neutralize_summary','reassign_summary_within_fold','repeat_temporal_mean','shuffle_time_bins','shuffle_spatial_blocks']:
 q=grp[(grp.condition==cond)&(grp.gate_mode=='learned')].sort_values('animal_id');assert q.animal_id.tolist()==base.animal_id.tolist()
 for m,v in effect(q.probability.to_numpy(),base.probability.to_numpy()).items():summ.append(dict(condition=cond,comparison='intervention minus baseline',metric=m,**v))
q=grp[(grp.condition=='baseline')&(grp.gate_mode=='equal')].sort_values('animal_id')
for m,v in effect(q.probability.to_numpy(),base.probability.to_numpy()).items():summ.append(dict(condition='equal_gate',comparison='intervention minus baseline',metric=m,**v))
for cond in ['baseline','temporal_0.25','temporal_0.5','temporal_0.75','repeat_temporal_mean','thin_0.25','thin_0.5','thin_0.75','thin_0.9']:
 a=grp[(grp.condition==cond)&(grp.gate_mode=='learned')].sort_values('animal_id')
 for ctrl in ['frozen_clean','equal']:
  b=grp[(grp.condition==cond)&(grp.gate_mode==ctrl)].sort_values('animal_id');assert a.animal_id.tolist()==b.animal_id.tolist()==base.animal_id.tolist()
  for m,v in effect(a.probability.to_numpy(),b.probability.to_numpy()).items():summ.append(dict(condition=cond,comparison='learned minus '+ctrl,metric=m,**v))
pd.DataFrame(summ).to_csv(out/'paired_effects.csv',index=False)
state={'completed':15,'total':15,'state':'COMPLETE','elapsed_seconds':round(time.time()-t0,1),'prediction_rows':len(allpred),'source_rows':len(grp)};(out/'progress.json').write_text(json.dumps(state,indent=2));print(json.dumps(state),flush=True)
