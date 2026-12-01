"""Validation-only decoding of count and zone outputs for lower position distance."""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from advanced_sweep import features,make_model
import run_experiments as exp
from train_unet import make_event_windows

HERE=Path(__file__).resolve().parent
PRE=HERE.parents[1]/"preprocessing"/"06_burst_utilization"
OUT=HERE/"joint_decode_results.json"
TEMPERATURES=(.7,1.,1.4)
COUNT_BIASES=(-.6,-.3,0.,.3,.6)
ZONE_WEIGHTS=(0.,.1,.25,.5,1.)

def latest_scene_outputs(cp,zp,ends,scene_id):
    ids=scene_id[ends]
    take=np.asarray([np.flatnonzero(ids==sid)[-1] for sid in np.unique(ids)],dtype=np.int64)
    return cp[take],zp[take],ids[take]

def decode(pc,pz,temp,bias,beta):
    logc=np.log(np.maximum(pc,1e-8))/temp
    logc=logc+bias*np.arange(4,dtype=np.float32)[None]
    if beta:
        logit=np.log(np.maximum(pz,1e-6)/np.maximum(1-pz,1e-6))
        for k in range(4):
            if k:logc[:,k]+=beta*np.sort(logit,axis=1)[:,-k:].sum(1)/np.sqrt(k)
    pred=logc.argmax(1)
    return np.eye(4,dtype=np.float32)[pred]

def metric(prob_count,prob_zone,ids,y,zones,points,centers):
    return exp.score(prob_count,prob_zone,ids,y,zones,np.arange(len(y)),points,centers)

def choose(pc,pz,val_ids,y,zones,points,centers):
    best=None;allrows=[]
    for temp in TEMPERATURES:
        for bias in COUNT_BIASES:
            for beta in ZONE_WEIGHTS:
                dec=decode(pc,pz,temp,bias,beta);m=metric(dec[val_ids],pz[val_ids],val_ids,y,zones,points,centers)
                key=(-m["sentinel_mean_distance_m"],m["occupancy_exact"],m["zone_macro_f1"],-m["count_mae"])
                row={"temperature":temp,"count_bias":bias,"zone_weight":beta,"validation":m,"key":key};allrows.append(row)
                if best is None or key>best["key"]:best=row
    return best,allrows

def report_source(name,pc,pz,y,zones,points,centers,split):
    val_ids=np.flatnonzero(split=="val");best,grid=choose(pc,pz,val_ids,y,zones,points,centers)
    pars=(best["temperature"],best["count_bias"],best["zone_weight"]);out={"selected_on_validation":dict(zip(("temperature","count_bias","zone_weight"),pars)),"metrics":{},"grid":grid}
    for part in ("val","test","blind"):
        ids=np.flatnonzero(split==part);dec=decode(pc[ids],pz[ids],*pars);out["metrics"][part]=metric(dec,pz[ids],ids,y,zones,points,centers)
    return out

def main():
    torch.set_num_threads(min(8,torch.get_num_threads()))
    a,frame,csi,offsets,target,points,zp,people,split,scene_id,y,zones,burst_split,centers,_=exp.build_dataset();exp.POINTS,exp.CENTERS=points,centers
    valid=(offsets[1:]-offsets[:-1])>0
    # Full-scene teacher probabilities, joined by stable record id/key.
    cf=pd.read_csv(HERE.parents[0]/"deep_learning"/"predictions.csv");cf=cf[cf.model.eq("Mantis_2026")].set_index("record_id")
    teacher_pc=np.zeros((len(frame),4),np.float32);teacher_pz=np.zeros((len(frame),9),np.float32)
    loc=np.load(PRE/"deep_location_probabilities.npz",allow_pickle=True);li={str(k):i for i,k in enumerate(loc["record_key"].astype(str))}
    for r in np.flatnonzero(valid):
        teacher_pc[r]=cf.loc[int(frame.record_id.iloc[r]),["p_0","p_1","p_2","p_3"]].to_numpy(float)
        teacher_pz[r]=loc["TCN"][li[str(frame.record_key.iloc[r])]]
    # Lightweight, one-burst student, then latest output for each scene.
    x,_,_=features(csi,offsets,frame,"detrended");seq,ends=make_event_windows(offsets,a["iq_index"],length=1)
    evsplit=np.asarray([frame.split.iloc[scene_id[i]] for i in ends]);student_pc=np.zeros((len(frame),4),np.float32);student_pz=np.zeros((len(frame),9),np.float32)
    bundle=torch.load(HERE/"streaming_distilled_student.pt",map_location="cpu",weights_only=False)
    models=[]
    for state in bundle["states"]:
        m=make_model("residual_2d",x.shape[1]);m.load_state_dict(state);m.eval();models.append(m)
    for part in ("train","val","test","blind"):
        event_ids=np.flatnonzero(evsplit==part);cp,zp2=[],[]
        with torch.inference_mode():
            for st in range(0,len(event_ids),32):
                xb=torch.from_numpy(x[seq[event_ids[st:st+32]]]);outs=[m(xb) for m in models]
                cp.append(np.mean([o[0].softmax(1).numpy() for o in outs],axis=0));zp2.append(np.mean([o[1].sigmoid().numpy() for o in outs],axis=0))
        cp=np.concatenate(cp);zp2=np.concatenate(zp2);take,_,rows=latest_scene_outputs(cp,zp2,ends[event_ids],scene_id)
        zone_latest=zp2[np.asarray([np.flatnonzero(scene_id[ends[event_ids]]==sid)[-1] for sid in np.unique(scene_id[ends[event_ids]])])]
        student_pc[rows]=take;student_pz[rows]=zone_latest
    # Exclude cache rows without accepted CSI; score arrays are indexed by scene rows.
    valid_ids=np.flatnonzero(valid);subset_split=split[valid_ids];sub_y=people[valid_ids];sub_z=target[valid_ids];sub_points=points[valid_ids];sub_centers=centers
    results={}
    for name,pc,pzv in (("full_scene_teacher",teacher_pc[valid_ids],teacher_pz[valid_ids]),("single_csi_student",student_pc[valid_ids],student_pz[valid_ids])):
        results[name]=report_source(name,pc,pzv,sub_y,sub_z,sub_points,sub_centers,subset_split)
    oracle_pc=np.eye(4,dtype=np.float32)[sub_y]
    results["oracle_count_with_teacher_zones"]={"metrics":{part:metric(oracle_pc[np.flatnonzero(subset_split==part)],teacher_pz[valid_ids][np.flatnonzero(subset_split==part)],np.flatnonzero(subset_split==part),sub_y,sub_z,sub_points,sub_centers) for part in ("val","test","blind")}}
    report={"status":"complete","goal_metric":"sentinel mean scene Euclidean distance; empty-empty is zero and count mismatch incurs sentinel distance","selection":"Validation-only grid over count temperature, monotonic count bias and top-zone evidence weight","grid":{"temperatures":TEMPERATURES,"count_biases":COUNT_BIASES,"zone_evidence_weights":ZONE_WEIGHTS},"valid_scenes":int(len(valid_ids)),"results":results}
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    concise={}
    for n,r in results.items():
        concise[n]={s:{k:round(v,4) for k,v in r["metrics"][s].items() if k in ("count_accuracy","count_within_one","occupancy_exact","zone_macro_f1","sentinel_mean_distance_m","sentinel_point_distance_m")} for s in ("val","test","blind")}
        if "selected_on_validation" in r:concise[n]["params"]=r["selected_on_validation"]
    print(json.dumps(concise,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
