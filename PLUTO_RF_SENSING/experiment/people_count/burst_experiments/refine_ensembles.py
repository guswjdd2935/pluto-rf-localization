"""Three-seed confirmation for the two validation-selected CSI candidates."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_experiments as exp
from advanced_sweep import make_model,features,aug,objective
from train_unet import make_event_windows
from scene_pool_sweep import pool_scenes,augment as augment_scene
SEEDS=(101,202,303);EPOCHS,PATIENCE=24,6
OUT=HERE/"refined_ensemble_results.json"

def infer(models,x,seq,device):
    for m in models:m.eval()
    pc,pz=[],[]
    with torch.inference_mode():
        for st in range(0,len(seq),16):
            xb=torch.from_numpy(x[seq[st:st+16]]).to(device)
            outputs=[m(xb) for m in models]
            pc.append(np.mean([a.softmax(1).cpu().numpy() for a,b in outputs],axis=0))
            pz.append(np.mean([b.sigmoid().cpu().numpy() for a,b in outputs],axis=0))
    return np.concatenate(pc),np.concatenate(pz)

def latest_indices(scene_ids):
    return np.asarray([np.flatnonzero(scene_ids==sid)[-1] for sid in np.unique(scene_ids)],dtype=np.int64)

def fit_advanced(seed,x,people,target,offsets,frame,train_scenes,val_seq,val_end,y,zones,scene_id,points,centers,device):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    classes={k:np.asarray([r for r in train_scenes if int(frame.people_count.iloc[r])==k]) for k in range(4)}
    model=make_model("residual_2d",x.shape[1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=6e-4,weight_decay=3e-4)
    bestscore=-1;state=None;bestepoch=0;stale=0
    for epoch in range(1,EPOCHS+1):
        model.train(); picks=[]
        for _ in range(384):
            cls=int(rng.integers(4));row=int(rng.choice(classes[cls]));lo,hi=map(int,offsets[row:row+2]);st=int(rng.integers(lo,hi-31))
            picks.append((row,st))
        rng.shuffle(picks)
        for st in range(0,len(picks),32):
            batch=picks[st:st+32];ids=np.stack([np.arange(a,a+32) for _,a in batch]);xb=aug(torch.from_numpy(x[ids]).to(device))
            yb=torch.as_tensor([int(people[r]) for r,_ in batch],device=device);zb=torch.from_numpy(target[np.asarray([r for r,_ in batch])]).to(device)
            a,b=model(xb);loss=F.cross_entropy(a,yb)+.8*F.binary_cross_entropy_with_logits(b,zb)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        cp,zp=infer([model],x,val_seq,device);m=exp.score(cp,zp,val_end,y,zones,scene_id,points,centers);s=objective(m)
        if s>bestscore:bestscore=s;bestepoch=epoch;stale=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        if stale>=PATIENCE:break
    model.load_state_dict(state);return model,state,bestepoch

def fit_scene(seed,x,y,zones,train_ids,val_ids,points,centers,device):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);classes={k:train_ids[y[train_ids]==k] for k in range(4)}
    model=make_model("residual_2d",x.shape[2]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=6e-4,weight_decay=5e-4)
    bestscore=-1;state=None;bestepoch=0;stale=0
    for epoch in range(1,EPOCHS+1):
        model.train();sample=[int(rng.choice(classes[int(rng.integers(4))])) for _ in range(128)];rng.shuffle(sample)
        for st in range(0,len(sample),16):
            ids=np.asarray(sample[st:st+16]);xb=augment_scene(torch.from_numpy(x[ids]).to(device));yb=torch.as_tensor(y[ids],device=device,dtype=torch.long);zb=torch.from_numpy(zones[ids]).to(device)
            a,b=model(xb);loss=F.cross_entropy(a,yb)+.8*F.binary_cross_entropy_with_logits(b,zb)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        model.eval()
        with torch.inference_mode():
            logits=[];zone=[]
            for st in range(0,len(val_ids),16):
                a,b=model(torch.from_numpy(x[val_ids[st:st+16]]).to(device));logits.append(a.softmax(1).cpu().numpy());zone.append(b.sigmoid().cpu().numpy())
        m=exp.score(np.concatenate(logits),np.concatenate(zone),val_ids,y,zones,np.arange(len(y)),points,centers);s=objective(m)
        if s>bestscore:bestscore=s;bestepoch=epoch;stale=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        if stale>=PATIENCE:break
    model.load_state_dict(state);return model,state,bestepoch

def main():
    started=time.perf_counter();torch.set_num_threads(min(8,torch.get_num_threads()));device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archive,frame,csi,offsets,target,points,zone_points,people,split,scene_id,y,zones,burst_split,centers,_=exp.build_dataset();exp.POINTS,exp.CENTERS=points,centers
    valid=(offsets[1:]-offsets[:-1])>0
    # Continuous 32-burst candidate.
    x,mean,std=features(csi,offsets,frame,"detrended");seq,ends=make_event_windows(offsets,archive["iq_index"]);event_split=np.asarray([frame.split.iloc[scene_id[i]] for i in ends]);vm=event_split=="val";vseq,vend=seq[vm],ends[vm]
    train_scenes=np.flatnonzero((split=="train")&((offsets[1:]-offsets[:-1])>=32));models=[];states=[];epochs=[]
    for seed in SEEDS:
        m,s,e=fit_advanced(seed,x,people,target,offsets,frame,train_scenes,vseq,vend,y,zones,scene_id,points,centers,device);models.append(m);states.append(s);epochs.append(e);print(f"continuous seed={seed} epoch={e}",flush=True)
    continuous={}
    for part in ("val","test","blind"):
        mask=event_split==part;cp,zp=infer(models,x,seq[mask],device);ee=ends[mask];continuous[part+"_all_windows"]=exp.score(cp,zp,ee,y,zones,scene_id,points,centers)
        ix=latest_indices(scene_id[ee]);continuous[part+"_latest"]=exp.score(cp[ix],zp[ix],ee[ix],y,zones,scene_id,points,centers)
    torch.save({"model_name":"residual_2d","preprocessor":"detrended","states":states,"seeds":SEEDS,"mean":mean,"std":std,"window_bursts":32,"zone_coordinates_m":centers.tolist()},HERE/"advanced_refined_ensemble.pt")
    # Full-scene model on all accepted bursts, pooled as per-scene mean+std.
    raw_meta=json.loads(str(archive["metadata"].item()));fraw=__import__("pandas").DataFrame(raw_meta);xs,pm,ps=pool_scenes(csi,offsets,archive["iq_index"],fraw,"mean_std");ids=np.flatnonzero(valid);xs=xs[ids];yy=people[ids];zz=target[ids];pp=points[ids];sp=split[ids]
    tr=np.flatnonzero(sp=="train");va=np.flatnonzero(sp=="val");models=[];states=[];epochs=[]
    for seed in SEEDS:
        m,s,e=fit_scene(seed,xs,yy,zz,tr,va,pp,centers,device);models.append(m);states.append(s);epochs.append(e);print(f"full_scene seed={seed} epoch={e}",flush=True)
    full={}
    for part in ("val","test","blind"):
        ii=np.flatnonzero(sp==part);pc=[];pz=[]
        for m in models:m.eval()
        with torch.inference_mode():
            for st in range(0,len(ii),16):
                outputs=[m(torch.from_numpy(xs[ii[st:st+16]]).to(device)) for m in models]
                pc.append(np.mean([a.softmax(1).cpu().numpy() for a,b in outputs],axis=0));pz.append(np.mean([b.sigmoid().cpu().numpy() for a,b in outputs],axis=0))
        full[part]=exp.score(np.concatenate(pc),np.concatenate(pz),ii,yy,zz,np.arange(len(yy)),pp,centers)
    torch.save({"model_name":"residual_2d","pool":"mean_std","states":states,"seeds":SEEDS,"mean":pm,"std":ps,"zone_coordinates_m":centers.tolist()},HERE/"scene_pool_refined_ensemble.pt")
    report={"status":"complete","seeds":SEEDS,"device":str(device),"elapsed_seconds":time.perf_counter()-started,"continuous_32_burst":{"best_epochs":epochs,"metrics":continuous},"full_scene_all_bursts":{"best_epochs":epochs,"metrics":full},"split":"scene-disjoint; validation early stopping only"}
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__":main()
