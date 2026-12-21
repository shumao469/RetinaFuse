"""One nested outer task, fully resumable, held-out predictions exported only after inner development."""
import argparse,copy,json,math,os,random,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import balanced_accuracy_score,average_precision_score,roc_auc_score,brier_score_loss,f1_score
from sklearn.model_selection import StratifiedKFold,StratifiedShuffleSplit
from torch.utils.data import TensorDataset,DataLoader,WeightedRandomSampler
from common import ROOT,CFG,sha,write_json
from models import Model,company
def csv_atomic(frame,path):
    path=Path(path);tmp=Path(str(path)+'.tmp');frame.to_csv(tmp,index=False);os.replace(tmp,path)
def stop_if_requested():
    if (ROOT/'STOP_REQUESTED').exists():
        print('STOP_REQUESTED: stop at the last complete epoch',flush=True);raise SystemExit(75)
def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
def save(p,data):
    tmp=Path(str(p)+'.tmp');torch.save(data,tmp);os.replace(tmp,p)
def ids_and_inputs(meta,name,condition):
    frames=[];stats=[]
    if condition not in ('legacy','v2'):raise ValueError('unknown stats version')
    for aid in meta.animal_id:
        with np.load(Path(CFG['input_cache'])/f'{aid}.npz',allow_pickle=False) as z:
            x=z['event_volume'].astype(np.float32,copy=True)
            s=z['legacy_stats' if condition=='legacy' else 'v2_stats'].astype(np.float32,copy=True)
        if x.shape!=(60,2,64,64) or s.shape!=(12,) or not np.isfinite(x).all() or not np.isfinite(s).all():raise ValueError(f'invalid cache {aid}')
        frames.append(x);stats.append(s)
    return np.stack(frames),np.stack(stats)
def fit_scaler(stats,index):
    mean=stats[index].mean(0);std=stats[index].std(0);return mean,np.maximum(std,1e-8)
def loader(frames,stats,labels,index,mean,std,training,s):
    dataset=TensorDataset(torch.from_numpy(frames[index]),torch.from_numpy((stats[index]-mean)/(std+1e-8)),torch.from_numpy(labels[index]).long())
    gen=torch.Generator().manual_seed(s)
    if training:
        counts=np.bincount(labels[index],minlength=2);weight=1/np.maximum(counts,1)[labels[index]]
        sampler=WeightedRandomSampler(torch.tensor(weight),len(index),replacement=True,generator=gen)
    else:sampler=None
    return DataLoader(dataset,batch_size=CFG['batch_size'],sampler=sampler,shuffle=False,num_workers=0,pin_memory=True,generator=gen)
@torch.no_grad()
def predict(net,dl,device):
    net.eval();out=[]
    for x,s,y in dl:out.append(net(x.to(device),s.to(device)).cpu().numpy())
    return np.concatenate(out)
def score(y,p,threshold):
    auc=roc_auc_score(y,p)if len(np.unique(y))==2 else None
    ap=average_precision_score(y,p)if len(np.unique(y))==2 else None
    return dict(auroc=auc,ap=ap,brier=brier_score_loss(y,p),balanced_accuracy=balanced_accuracy_score(y,p>=threshold)if len(np.unique(y))==2 else None)
def select_threshold(y,p):
    best=None;thr=.5
    for t in np.arange(0,1.001,.01):
        pred=p>=t;ba=balanced_accuracy_score(y,pred);f1=f1_score(y,pred,zero_division=0);acc=np.mean(y==pred)
        key=(ba,f1,acc,-abs(t-.5))
        if best is None or key>best:best=key;thr=float(t)
    return thr
def train_run(name,frames,stats,labels,fit,validation,folder,runseed,epochs=None):
    assert validation is None and epochs is not None
    folder.mkdir(parents=True,exist_ok=True);done=folder/'complete.json';bundle=folder/'bundle.pt'
    if done.exists():
        result=json.loads(done.read_text(encoding='utf8'))
        if not bundle.is_file() or result.get('checkpoint_sha256')!=sha(bundle):raise RuntimeError('completed bundle hash mismatch')
        return result,torch.load(bundle,map_location='cpu',weights_only=False)
    seed(runseed);device=torch.device('cuda:0');mean,std=fit_scaler(stats,fit)
    train_dl=loader(frames,stats,labels,fit,mean,std,True,runseed);val_dl=loader(frames,stats,labels,validation,mean,std,False,runseed+1)if validation is not None else None
    net=Model(name).to(device);optim=net.optimizer()
    lossfn=company.FocalLoss(alpha=CFG['focal_alpha'],gamma=CFG['focal_gamma'])
    total=epochs or CFG['max_epochs'];warm=CFG['warmup_epochs'];horizon=CFG['schedule_horizon']
    assert 1<=total<=horizon and 1<=warm<horizon
    scheduler=torch.optim.lr_scheduler.LambdaLR(optim,lambda ep:(ep+1)/warm if ep<warm else .5*(1+math.cos(math.pi*(ep-warm)/max(1,horizon-warm))))
    start=0;best=-1;best_epoch=1;bad=0;top=[];logs=[];resume=folder/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location=device,weights_only=False);net.load_state_dict(state['model']);optim.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);start=state['epoch'];best=state['best'];best_epoch=state['best_epoch'];bad=state['bad'];top=state['top'];logs=state['logs'];random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'].cpu());torch.cuda.set_rng_state_all([s.cpu()for s in state['cuda_rng']]);train_dl.sampler.generator.set_state(state['sampler_rng'].cpu())
    for ep in range(start,total):
        stop_if_requested()
        if validation is not None and bad>=CFG['patience']:break
        timer=time.monotonic();net.train();losses=[];learning_rate=float(optim.param_groups[0]['lr'])
        for x,s,y in train_dl:
            x=x.to(device);s=s.to(device);y=y.to(device);optim.zero_grad(set_to_none=True);logits=net(x,s);loss=lossfn(logits,y);assert torch.isfinite(loss),'nonfinite loss';loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);optim.step();losses.append(float(loss.detach()))
        scheduler.step();monitor=None;ap=None
        statecpu={k:v.detach().cpu().clone()for k,v in net.state_dict().items()}
        top.append((0.,0.,ep+1,statecpu));top=top[-CFG['checkpoint_ensemble']:];best_epoch=ep+1
        logs.append(dict(epoch=ep+1,learning_rate=learning_rate,loss=float(np.mean(losses)),seconds=time.monotonic()-timer))
        csv_atomic(pd.DataFrame(logs),folder/'epoch_metrics.csv')
        if (ep+1)%5==0 and ep+1<total:save(resume,dict(model=net.state_dict(),optimizer=optim.state_dict(),scheduler=scheduler.state_dict(),epoch=ep+1,best=best,best_epoch=best_epoch,bad=bad,top=top,logs=logs,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),sampler_rng=train_dl.sampler.generator.get_state()))
        print(f'{folder.parent.name}/{folder.name} epoch {ep+1}/{total} loss={logs[-1]["loss"]:.4f} innerBA={monitor} sec={logs[-1]["seconds"]:.1f}',flush=True)
        if validation is not None and bad>=CFG['patience']:break
    result=dict(model=name,seed=runseed,selected_epoch=best_epoch,epochs_trained=len(logs),parameter_count=sum(p.numel()for p in net.parameters()),fit_indices=list(map(int,fit)),validation_indices=list(map(int,validation))if validation is not None else [],scaler_fit_only=True)
    b=dict(states=[q[3]for q in top],mean=mean,std=std,selected_epoch=best_epoch,metadata=result)
    save(bundle,b);result['checkpoint_sha256']=sha(bundle);write_json(done,result);return result,b
@torch.no_grad()
def ensemble(name,b,frames,stats,labels,index):
    dl=loader(frames,stats,labels,index,b['mean'],b['std'],False,0);alllog=[];net=Model(name).cuda()
    for state in b['states']:net.load_state_dict(state);alllog.append(predict(net,dl,'cuda:0'))
    return torch.softmax(torch.tensor(np.stack(alllog).mean(0)),1)[:,1].numpy()
def task(spec):
    stop_if_requested()
    torch.set_num_threads(CFG['cpu_threads']);meta=pd.read_csv(ROOT/'data/animal_manifest.csv',usecols=['animal_id','source_family','outer_fold']);labels=np.zeros(len(meta),dtype=int)
    if spec['design']!='fivefold':raise ValueError('only locked source-family fivefold is allowed')
    folder=ROOT/'runs'/spec['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    test=np.flatnonzero(meta.outer_fold.eq(spec['held_out']));development=np.flatnonzero(~meta.outer_fold.eq(spec['held_out']))
    assert len(test)==24 and len(development)==96 and not set(test)&set(development)
    assert set(meta.iloc[test].source_family).isdisjoint(set(meta.iloc[development].source_family))
    dev_labels=pd.read_csv(ROOT/'data'/f"fold{spec['held_out']}_development_labels.csv").set_index('animal_id')
    if set(dev_labels.index)!=set(meta.iloc[development].animal_id):raise RuntimeError('development label IDs mismatch')
    labels[development]=dev_labels.loc[meta.iloc[development].animal_id,'label'].to_numpy(int)
    assert len(np.unique(labels[development]))==2
    # Outer-held-out tensors and labels remain unread until inner selection and final fitting finish.
    devframe,devstats=ids_and_inputs(meta.iloc[development],spec['model'],spec['stats'])
    frame=np.zeros((len(meta),)+devframe.shape[1:],dtype=np.float32);frame[development]=devframe
    stats=np.zeros((len(meta),devstats.shape[1]),dtype=np.float32);stats[development]=devstats
    del devframe,devstats
    innerps=[];innerids=[];epochs=[];split_rows=[]
    if spec['design']=='fivefold':
        split=pd.read_csv(ROOT/'data/split_manifest.csv');part=split[(split.outer_fold==spec['held_out'])&split.role.eq('inner_val')]
        inner=[(np.array([i for i in development if meta.iloc[i].animal_id not in set(part[part.inner_fold.eq(k)].animal_id)]),np.array([i for i in development if meta.iloc[i].animal_id in set(part[part.inner_fold.eq(k)].animal_id)]))for k in range(1,6)]
    else:
        sk=StratifiedKFold(n_splits=5,shuffle=True,random_state=42);inner=[(development[a],development[b])for a,b in sk.split(development,labels[development])]
    for k,(fit,validation)in enumerate(inner,1):
        assert len(validation)>0 and set(fit).isdisjoint(test) and set(validation).isdisjoint(test)
        sm=pd.read_csv(ROOT/'data/selector_manifest.csv');spart=sm[sm.outer_fold.eq(spec['held_out'])&sm.inner_fold.eq(k)]
        sa=set(spart.loc[spart.role.eq('selector_train'),'animal_id']);sb=set(spart.loc[spart.role.eq('selector_val'),'animal_id'])
        assert len(spart)==len(sa)+len(sb) and sa.isdisjoint(sb)
        selector_fit=np.array([i for i in fit if meta.iloc[i].animal_id in sa],dtype=int);selector_val=np.array([i for i in fit if meta.iloc[i].animal_id in sb],dtype=int)
        assert len(selector_fit)==len(sa) and len(selector_val)==len(sb)
        assert set(selector_fit).isdisjoint(selector_val) and set(selector_fit)|set(selector_val)==set(fit)
        assert set(selector_fit).isdisjoint(validation) and set(selector_val).isdisjoint(validation)
        assert set(meta.iloc[selector_fit].source_family).isdisjoint(set(meta.iloc[selector_val].source_family))
        assert set(meta.iloc[fit].source_family).isdisjoint(set(meta.iloc[validation].source_family))
        assert len(np.unique(labels[selector_fit]))==2 and len(np.unique(labels[selector_val]))==2
        base_seed=spec['seed']+k*100+int(spec['partition_index'])*10000
        chosen=CFG['selector_epochs'][f"{spec['held_out']}_{spec['seed']}"][k-1]
        epochs.append(chosen)
        _,crossfit=train_run(spec['model'],frame,stats,labels,fit,None,folder/f'crossfit_{k}',base_seed+500000,epochs=chosen)
        innerps.extend(ensemble(spec['model'],crossfit,frame,stats,labels,validation));innerids.extend(validation)
        for role,idx in [('inner_train',fit),('inner_val',validation),('selector_train',selector_fit),('selector_val',selector_val)]:
            split_rows.extend(dict(inner_fold=k,animal_id=meta.iloc[i].animal_id,role=role)for i in idx)
    assert sorted(innerids)==sorted(development.tolist());threshold=select_threshold(labels[innerids],np.array(innerps));duration=max(1,int(round(np.median(epochs))))
    csv_atomic(pd.DataFrame(split_rows),folder/'inner_split_manifest.csv')
    info,b=train_run(spec['model'],frame,stats,labels,development,None,folder/'final',spec['seed']+900+int(spec['partition_index'])*10000,epochs=duration)
    # Lock development outputs before opening any outer-test label or input file.
    csv_atomic(pd.DataFrame(dict(animal_id=meta.iloc[i].animal_id,label=int(labels[i]),probability=float(p))for i,p in zip(innerids,innerps)),folder/'inner_oof.csv')
    write_json(folder/'selection_locked.json',dict(threshold=threshold,selected_epochs=duration,inner_selected_epochs=epochs,inner_oof_sha256=sha(folder/'inner_oof.csv'),final_checkpoint_sha256=sha(folder/'final/bundle.pt'),selector_evidence_hash=CFG['selector_evidence_hash'],crossfit_bundle_sha256=[sha(folder/f'crossfit_{k}/bundle.pt') for k in range(1,6)],test_inputs_loaded=False,test_labels_loaded=False))
    stop_if_requested()
    testframe,teststats=ids_and_inputs(meta.iloc[test],spec['model'],spec['stats']);frame[test]=testframe;stats[test]=teststats
    test_labels=pd.read_csv(ROOT/'data'/f"fold{spec['held_out']}_heldout_labels.csv").set_index('animal_id')
    if set(test_labels.index)!=set(meta.iloc[test].animal_id):raise RuntimeError('held-out label IDs mismatch')
    labels[test]=test_labels.loc[meta.iloc[test].animal_id,'label'].to_numpy(int)
    probabilities=ensemble(spec['model'],b,frame,stats,labels,test)
    # Post-lock paired interventions at inference only, all on the untouched outer partition.
    net=Model(spec['model']).cuda().eval()
    dl=loader(frame,stats,labels,test,b['mean'],b['std'],False,0)
    estimates=[];checks=[];slopes=[]
    with torch.no_grad():
        for state in b['states']:
            net.load_state_dict(state)
            pred=[];diag=[]
            for xx,ss,_ in dl:
                xx=xx.cuda();ss=ss.cuda()
                y1=net(xx,ss);diag.append(net.last.cpu().numpy())
                if spec['model'].startswith('Residual-'):
                    y2=net(xx,ss,intervention='intercept');y3=net(xx,ss,intervention='off')
                else:y2=y3=y1
                pred.append(torch.stack([y1,y2,y3],1).cpu())
            estimates.append(torch.cat(pred));checks.append(np.concatenate(diag));slopes.append(net.gain.cpu().numpy().copy())
    xp=torch.stack(estimates).mean(0).softmax(-1)[:,:,1].numpy()
    assert np.allclose(xp[:,0],probabilities,atol=1e-6,rtol=0)
    diagnostic=meta.iloc[test][['animal_id','source_family','outer_fold']].copy()
    diagnostic[['probe_p','coefficient','relative_update_norm']]=np.mean(checks,axis=0)
    diagnostic['prediction_p']=probabilities
    if spec['model'].startswith('Residual-'):
        diagnostic['intercept_only_p']=xp[:,1];diagnostic['residual_off_p']=xp[:,2]
        diagnostic['intercept']=np.mean(slopes,axis=0)[0];diagnostic['slope']=np.mean(slopes,axis=0)[1]
        assert np.max(checks,axis=(0,1))[2]<=CFG['residual_cap']+1e-5
        if spec['model']=='Residual-global':
            assert np.allclose(xp[:,0],xp[:,1],atol=1e-6,rtol=0)
    csv_atomic(diagnostic,folder/'gate_checks.csv')
    df=meta.iloc[test][['animal_id','source_family','outer_fold']].copy();df['label']=labels[test];df['probability']=probabilities;df['threshold']=threshold;df['prediction']=(probabilities>=threshold).astype(int)
    for key in ['model','design','stats','seed','held_out']:df[key]=spec[key]
    csv_atomic(df,folder/'predictions.csv')
    result=dict(gate_checks_sha256=sha(folder/'gate_checks.csv'),task=spec,threshold=threshold,selected_epochs=duration,inner_selected_epochs=epochs,fit_animals=meta.iloc[development].animal_id.tolist(),test_animals=meta.iloc[test].animal_id.tolist(),test_metrics=score(labels[test],probabilities,threshold),protocol_sha256=sha(ROOT/'protocol.json'),input_manifest_sha256=sha(ROOT/'data/animal_manifest.csv'),vendor_sha256=sha(ROOT/'vendor/train_fusion.py'),predictions_sha256=sha(folder/'predictions.csv'),parameter_count=info['parameter_count'])
    write_json(folder/'complete.json',result);print('COMPLETED',spec['id'],result['test_metrics'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--task',required=True);args=ap.parse_args();task(json.loads(args.task))
