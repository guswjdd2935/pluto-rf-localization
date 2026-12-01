"""Compare streaming CSI windows of 1, 4 and 8 accepted bursts."""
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

SEEDS=(111,222,333);WINDOWS=(1,4,8);EPOCHS,PATIENCE=24,6;BATCH,SAMPLES=32,384
OUT=HERE/"streaming_window_results.json"

def predict(models,x,seq,device):
    for m in models:m.eval()
    pc,pz=[],[]
    with torch.inference_mode():
        for st in range(0,len(seq),16):
            xb=torch.from_numpy(x[seq[st:st+16]]).to(device); out=[m(xb) for m in models]
            pc.append(np.mean([a.softmax(1).cpu().numpy() for a,b in out],0));pz.append(np.mean([b.sigmoid().cpu().numpy() for a,b in out],0))
    return np.concatenate(pc),np.concatenate(pz)

def smooth_by_scene(cp,zp,ends,scene_id,order):
    # Average the latest q outputs causally; state resets at each held-out scene.
    outc=cp.copy();outz=zp.copy()
    for sid in np.unique(scene_id[ends]):
        ix=np.flatnonzero(scene_id[ends]==sid)
        for j,pos in enumerate(ix):
            hist=ix[max(0,j-order+1):j+1]
            outc[pos]=cp[hist].mean(0);outz[pos]=zp[hist].mean(0)
    return outc,outz

def metric(cp,zp,ids,ends,y,zones,scene_id,points,centers):
    return exp.score(cp,zp,ends[ids],y,zones,scene_id,points,centers)

def latency(models,k,device):
    # Forward-only latency; excludes radio acquisition, preamble search and CSI extraction.
    x=torch.randn(1,k,2,256,device=device)
    for m in models:m.eval()
    times=[]
    with torch.inference_mode():
        for _ in range(20):
            for m in models:m(x)
        for _ in range(150):
            t=time.perf_counter()
            for m in models:m(x)
            if device.type=="cuda":torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1000)
    return {"ensemble_3_median_ms":float(np.median(times)),"ensemble_3_p95_ms":float(np.percentile(times,95)),"members":len(models)}

def main():
    started=time.perf_counter();torch.set_num_threads(min(8,torch.get_num_threads()));device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archive,frame,csi,offsets,target,points,zone_points,people,split,scene_id,y,zones,burst_split,centers,_=exp.build_dataset();exp.POINTS,exp.CENTERS=points,centers
    x,mean,std=features(csi,offsets,frame,"detrended")
    seconds=archive["seconds"]; raw_index=archive["iq_index"]
    valid_scenes=np.flatnonzero(offsets[1:]>offsets[:-1]);results={};saved={}
    for k in WINDOWS:
        seq,ends=make_event_windows(offsets,raw_index,length=k)
        event_split=np.asarray([frame.split.iloc[scene_id[i]] for i in ends]);valmask=event_split=="val";vseq,vend=seq[valmask],ends[valmask]
        train_scenes=np.asarray([r for r in valid_scenes if frame.split.iloc[r]=="train" and offsets[r+1]-offsets[r]>=k],dtype=np.int64)
        byclass={c:np.asarray([r for r in train_scenes if people[r]==c],dtype=np.int64) for c in range(4)}
        members=[];states=[];bestepochs=[]
        for seed in SEEDS:
            torch.manual_seed(seed);rng=np.random.default_rng(seed);model=make_model("residual_2d",x.shape[1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=6e-4,weight_decay=3e-4)
            bestscore=-1.;state=None;bestepoch=0;stale=0
            for epoch in range(1,EPOCHS+1):
                model.train();picks=[]
                for _ in range(SAMPLES):
                    cls=int(rng.integers(4));row=int(rng.choice(byclass[cls]));lo,hi=map(int,offsets[row:row+2]);start=int(rng.integers(lo,hi-k+1));picks.append((row,start))
                rng.shuffle(picks)
                for st in range(0,SAMPLES,BATCH):
                    batch=picks[st:st+BATCH];ids=np.stack([np.arange(a,a+k) for _,a in batch]);xb=aug(torch.from_numpy(x[ids]).to(device))
                    yb=torch.as_tensor([people[r] for r,_ in batch],device=device);zb=torch.from_numpy(target[np.asarray([r for r,_ in batch])]).to(device)
                    a,b=model(xb);loss=F.cross_entropy(a,yb)+.8*F.binary_cross_entropy_with_logits(b,zb)
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                cp,zp=predict([model],x,vseq,device);m=exp.score(cp,zp,vend,y,zones,scene_id,points,centers);s=objective(m)
                if s>bestscore:bestscore=s;bestepoch=epoch;stale=0;state={a:b.detach().cpu().clone() for a,b in model.state_dict().items()}
                else:stale+=1
                if stale>=PATIENCE:break
            model.load_state_dict(state);members.append(model);states.append(state);bestepochs.append(bestepoch)
            print(f"k={k} seed={seed} epoch={bestepoch} val={bestscore:.4f}",flush=True)
        part_metrics={};part_latest={};smoothing={"mean_2":{},"mean_3":{}}
        for part in ("val","test","blind"):
            mask=event_split==part;part_seq,part_end=seq[mask],ends[mask];cp,zp=predict(members,x,part_seq,device)
            part_metrics[part]=exp.score(cp,zp,part_end,y,zones,scene_id,points,centers)
            sids=scene_id[part_end];latest=np.asarray([np.flatnonzero(sids==sid)[-1] for sid in np.unique(sids)],dtype=np.int64)
            part_latest[part]=exp.score(cp[latest],zp[latest],part_end[latest],y,zones,scene_id,points,centers)
            for q,name in ((2,"mean_2"),(3,"mean_3")):
                sc,sz=smooth_by_scene(cp,zp,part_end,scene_id,q)
                smoothing[name][part]=exp.score(sc[latest],sz[latest],part_end[latest],y,zones,scene_id,points,centers)
        first_wait=[]
        for row in valid_scenes:
            ev=np.flatnonzero(scene_id[ends]==row)
            if len(ev):first_wait.append(float(seconds[ends[ev[0]]]-seconds[offsets[row]]))
        results[str(k)]={"window_bursts":k,"models":3,"best_epochs":bestepochs,"valid_events":int(len(ends)),"first_result_wait_seconds":{"median":float(np.median(first_wait)),"p90":float(np.percentile(first_wait,90))},"forward_latency":latency(members,k,device),"all_event_metrics":part_metrics,"latest_per_scene":part_latest,"causal_smoothing_latest_per_scene":smoothing}
        saved[str(k)]={"states":states,"seeds":SEEDS}
        print(f"k={k} wait_p50={np.median(first_wait):.3f}s blind={part_latest['blind']['count_accuracy']:.3f}/{part_latest['blind']['occupancy_exact']:.3f}/{part_latest['blind']['sentinel_mean_distance_m']:.3f}m",flush=True)
    # Save only one compact ensemble per tested window length plus evaluation JSON.
    for k in WINDOWS:
        torch.save({"model_name":"residual_2d","preprocessor":"detrended","window_bursts":k,"states":saved[str(k)]["states"],"seeds":SEEDS,"feature_mean":mean,"feature_std":std,"zone_coordinates_m":centers.tolist()},HERE/f"streaming_k{k}.pt")
    report={"status":"complete","input":"fixed joint-CFO/PDP-LMMSE approved CSI cache; per-burst log-amplitude detrended feature","windows":list(WINDOWS),"seeds":SEEDS,"split_unit":"scene-disjoint","selection":"early stopping by Validation composite; Test and Blind held out","device":str(device),"forward_latency_scope":"model forward only; radio, preamble/CFO/CSI extraction excluded","wait_scope":"recorded seconds from first accepted CSI to first event window under 40-IQ-index (~2-second) event boundaries","smoothing":"causal trailing probability mean; resets at scene boundary for offline evaluation","elapsed_seconds":time.perf_counter()-started,"results":results}
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps({"elapsed_seconds":report["elapsed_seconds"],"device":str(device),"results":{k:{"wait":v["first_result_wait_seconds"],"latency":v["forward_latency"],"blind":v["latest_per_scene"]["blind"]} for k,v in results.items()}},ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__":main()
