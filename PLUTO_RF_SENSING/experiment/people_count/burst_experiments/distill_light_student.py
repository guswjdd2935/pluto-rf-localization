"""Distill full-scene count/location teacher probabilities into a one-CSI student."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_experiments as exp
from advanced_sweep import make_model,features,aug,objective
from train_unet import make_event_windows

SEEDS=(111,222,333)
CONFIGS=(
    ("supervised",0.,0.),
    ("count_distill",.5,0.),
    ("zone_distill",0.,.5),
    ("joint_distill",.5,.5),
    ("strong_joint_distill",1.,1.),
)
TEMP=2.0
EPOCHS,PATIENCE,BATCH,SAMPLES=24,6,32,384
OUT_JSON=HERE/"distill_results.json"
OUT_MODEL=HERE/"streaming_distilled_student.pt"

def infer(models,x,seq,device):
    for m in models:m.eval()
    cp,zp=[],[]
    with torch.inference_mode():
        for st in range(0,len(seq),32):
            xb=torch.from_numpy(x[seq[st:st+32]]).to(device);out=[m(xb) for m in models]
            cp.append(np.mean([a.softmax(1).cpu().numpy() for a,b in out],axis=0));zp.append(np.mean([b.sigmoid().cpu().numpy() for a,b in out],axis=0))
    return np.concatenate(cp),np.concatenate(zp)

def latest(ends,scene_id):
    ids=scene_id[ends]
    return np.asarray([np.flatnonzero(ids==sid)[-1] for sid in np.unique(ids)],dtype=np.int64)

def score_split(models,x,seq,ends,y,zones,scene_id,points,centers,device):
    cp,zp=infer(models,x,seq,device);ix=latest(ends,scene_id)
    return exp.score(cp[ix],zp[ix],ends[ix],y,zones,scene_id,points,centers)

def main():
    started=time.perf_counter();torch.set_num_threads(min(8,torch.get_num_threads()));device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archive,frame,csi,offsets,target,points,zone_points,people,split,scene_id,y,zones,burst_split,centers,_=exp.build_dataset();exp.POINTS,exp.CENTERS=points,centers
    x,mean,std=features(csi,offsets,frame,"detrended")
    # Teacher count probabilities (Mantis) and zone probabilities (TCN), aligned by stable scene key.
    count_file=pd.read_csv(HERE.parents[0]/"deep_learning"/"predictions.csv");count_file=count_file[count_file.model.eq("Mantis_2026")].set_index("record_id")
    valid_scene=(offsets[1:]-offsets[:-1])>0
    teacher_count=np.zeros((len(frame),4),dtype=np.float32)
    for row in np.flatnonzero(valid_scene):
        teacher_count[row]=count_file.loc[int(frame.record_id.iloc[row]),["p_0","p_1","p_2","p_3"]].to_numpy(float)
    loc=np.load(exp.PRE/"deep_location_probabilities.npz",allow_pickle=True);loc_index={str(k):i for i,k in enumerate(loc["record_key"].astype(str))}
    teacher_zone=np.zeros((len(frame),9),dtype=np.float32)
    for row in np.flatnonzero(valid_scene):
        teacher_zone[row]=loc["TCN"][loc_index[str(frame.record_key.iloc[row])]]
    seq,ends=make_event_windows(offsets,archive["iq_index"],length=1);event_split=np.asarray([frame.split.iloc[scene_id[i]] for i in ends]);val_mask=event_split=="val";vseq,vend=seq[val_mask],ends[val_mask]
    train_scenes=np.flatnonzero((split=="train")&((offsets[1:]-offsets[:-1])>0));byclass={k:np.asarray([r for r in train_scenes if people[r]==k],dtype=np.int64) for k in range(4)}
    ntrain=len(train_scenes);positives=target[train_scenes].sum(0);posw=torch.as_tensor((ntrain-positives)/np.maximum(positives,1),device=device,dtype=torch.float32)
    base=torch.load(HERE/"streaming_k1.pt",map_location="cpu",weights_only=False)
    teacher_metrics={}
    for part in ("val","test","blind"):
        ids=np.flatnonzero((split==part)&valid_scene);teacher_metrics[part]=exp.score(teacher_count[ids],teacher_zone[ids],ids,people,target,np.arange(len(frame)),points,centers)
    runs=[]
    for name,alpha,beta in CONFIGS:
        members=[];states=[];epochs=[]
        for m_idx,seed in enumerate(SEEDS):
            torch.manual_seed(seed+27000);rng=np.random.default_rng(seed+27000)
            model=make_model("residual_2d",x.shape[1]).to(device);model.load_state_dict(base["states"][m_idx])
            opt=torch.optim.AdamW(model.parameters(),lr=9e-5,weight_decay=3e-4);best=-1.;state=None;bestepoch=0;stale=0
            for epoch in range(1,EPOCHS+1):
                model.train();samples=[]
                for _ in range(SAMPLES):
                    cls=int(rng.integers(4));row=int(rng.choice(byclass[cls]));lo,hi=map(int,offsets[row:row+2]);burst=int(rng.integers(lo,hi));samples.append((row,burst))
                rng.shuffle(samples)
                for st in range(0,SAMPLES,BATCH):
                    batch=samples[st:st+BATCH];rows=np.asarray([a for a,b in batch]);bursts=np.asarray([b for a,b in batch]);xb=aug(torch.from_numpy(x[bursts,None]).to(device))
                    yc=torch.as_tensor(people[rows],device=device,dtype=torch.long);hard_zone=torch.from_numpy(target[rows]).to(device)
                    tc=torch.from_numpy(teacher_count[rows]).to(device);tz=torch.from_numpy(teacher_zone[rows]).to(device)
                    c,z=model(xb);loss=F.cross_entropy(c,yc)+.8*F.binary_cross_entropy_with_logits(z,hard_zone,pos_weight=posw)
                    if alpha:
                        teacher_soft=tc.clamp_min(1e-7).pow(1/TEMP);teacher_soft=teacher_soft/teacher_soft.sum(1,keepdim=True)
                        loss=loss+alpha*(TEMP*TEMP)*F.kl_div(F.log_softmax(c/TEMP,dim=1),teacher_soft,reduction="batchmean")
                    if beta:loss=loss+beta*F.binary_cross_entropy_with_logits(z,tz)
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                cp,zp=infer([model],x,vseq,device);ix=latest(vend,scene_id);met=exp.score(cp[ix],zp[ix],vend[ix],y,zones,scene_id,points,centers);val_score=objective(met)
                if val_score>best:best=val_score;bestepoch=epoch;stale=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else:stale+=1
                if stale>=PATIENCE:break
            model.load_state_dict(state);members.append(model);states.append(state);epochs.append(bestepoch)
            print(f"{name} seed={seed} epoch={bestepoch}",flush=True)
        metrics={}
        for part in ("val","test","blind"):
            ids=np.flatnonzero(event_split==part);metrics[part]=score_split(members,x,seq[ids],ends[ids],y,zones,scene_id,points,centers,device)
        runs.append({"name":name,"alpha_count_kd":alpha,"beta_zone_kd":beta,"best_epochs":epochs,"validation_score":objective(metrics["val"]),"metrics":metrics,"states":states})
        print(f"{name} val_score={runs[-1]['validation_score']:.4f} blind_distance={metrics['blind']['sentinel_mean_distance_m']:.3f}m",flush=True)
    best=max(runs,key=lambda r:r["validation_score"])
    torch.save({"model_name":"residual2d_single_csi_teacher_distilled","states":best["states"],"seeds":SEEDS,"alpha_count_kd":best["alpha_count_kd"],"beta_zone_kd":best["beta_zone_kd"],"temperature":TEMP,"feature":"detrended_log_amplitude","feature_mean":mean,"feature_std":std,"zone_coordinates_m":centers.tolist()},OUT_MODEL)
    previous=json.loads((HERE/"streaming_window_results.json").read_text(encoding="utf-8"))
    report={"status":"complete","student":"one approved CSI burst; compact residual2d backbone with count and zone heads","teacher":"scene-level Mantis count + TCN zone probabilities; used only as offline soft targets","teacher_online_inference_required":False,"split_unit":"scene-disjoint","selection":"Validation composite only; Test and Blind remain held out","temperature":TEMP,"device":str(device),"selected_by_validation":best["name"],"baseline_light_student":{part:previous["results"]["1"]["latest_per_scene"][part] for part in ("val","test","blind")},"teacher_metrics":teacher_metrics,"runs":[{k:v for k,v in r.items() if k!="states"} for r in runs],"selected_metrics":best["metrics"],"checkpoint":str(OUT_MODEL),"elapsed_seconds":time.perf_counter()-started}
    OUT_JSON.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"selected":report["selected_by_validation"],"student":best["metrics"],"teacher":teacher_metrics,"baseline":report["baseline_light_student"],"elapsed_seconds":report["elapsed_seconds"],"checkpoint":str(OUT_MODEL)},ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__":main()
