"""Compare full-scene approved-burst pooling with compact temporal nets."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as exp
from advanced_sweep import make_model

SEED=20261126
EPOCHS,PATIENCE,BATCH=50,9,16
POOLS=("logmean","logmedian","mean_std")
ARCHS=("temporal_cnn","frame_transformer","residual_2d")
JSON_PATH=HERE/"scene_pool_sweep.json"
CSV_PATH=HERE/"scene_pool_sweep.csv"
MODEL_PATH=HERE/"scene_pool_best.pt"


def pool_scenes(csi, offsets, iq_index, frame, method):
    result=[]
    log=np.log(np.maximum(np.abs(csi),1e-10)).astype(np.float32)
    for lo,hi in zip(offsets[:-1],offsets[1:]):
        ids=np.arange(int(lo),int(hi))
        if not len(ids):
            result.append(np.zeros((32, 2 if method=="mean_std" else 1, 256),np.float32)); continue
        ids=ids[np.argsort(iq_index[ids])]
        bins=np.array_split(ids,32)
        rows=[]
        for b in bins:
            if not len(b): b=ids
            if method=="logmean": row=log[b].mean(0)[None]
            elif method=="logmedian": row=np.median(log[b],axis=0)[None]
            elif method=="mean_std": row=np.stack([log[b].mean(0),log[b].std(0)],axis=0)
            else: raise ValueError(method)
            rows.append(row)
        result.append(np.stack(rows))
    x=np.asarray(result,dtype=np.float32)
    train=frame.split.to_numpy()=="train"
    mean=x[train].mean(axis=(0,1),keepdims=True)
    std=np.maximum(x[train].std(axis=(0,1),keepdims=True),.05)
    return np.clip((x-mean)/std,-8,8).astype(np.float32),mean.astype(np.float32),std.astype(np.float32)


def augment(x):
    # Session gain shifts, sensor noise, and slight temporal boundary variation.
    x=x+torch.randn((len(x),1,1,1),device=x.device)*.25
    x=x+torch.randn_like(x)*.03
    if torch.rand((),device=x.device)<.4:
        shift=int(torch.randint(-1,2,(),device=x.device))
        if shift: x=torch.roll(x,shift,dims=1)
    for i in range(len(x)):
        if torch.rand((),device=x.device)<.25:
            st=int(torch.randint(0,248,(),device=x.device)); x[i,:,:,st:st+8]=0
    return x


def score_model(model,x,ids,y,zones,points,centers,device):
    model.eval(); pc=[]; pz=[]
    with torch.inference_mode():
        for start in range(0,len(ids),16):
            a,b=model(torch.from_numpy(x[ids[start:start+16]]).to(device))
            pc.append(a.softmax(1).cpu().numpy()); pz.append(b.sigmoid().cpu().numpy())
    scene_rows=np.arange(len(y),dtype=np.int64)
    return exp.score(np.concatenate(pc),np.concatenate(pz),ids,y,zones,scene_rows,points,centers),np.concatenate(pc),np.concatenate(pz)


def objective(m):
    return .20*m["count_balanced_accuracy_present"]+.25*m["occupancy_exact"]+.15*m["zone_macro_f1"]+.20*m["within_1m"]+.20*max(0.,1.-m["sentinel_mean_distance_m"]/2.)


def main():
    start=time.perf_counter(); torch.manual_seed(SEED); np.random.seed(SEED)
    torch.set_num_threads(min(8,torch.get_num_threads())); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archive,frame,csi,offsets,target,points,zone_points,people,split,scene_id,y_burst,zones_burst,burst_split,centers,event_ids=exp.build_dataset()
    exp.POINTS,exp.CENTERS=points,centers
    valid=np.flatnonzero(offsets[1:]>offsets[:-1]); y=people[valid]; zones=target[valid]; pts=points[valid]; parts=split[valid]
    tr=np.flatnonzero(parts=="train"); val=np.flatnonzero(parts=="val")
    by_class={k:tr[y[tr]==k] for k in range(4)}
    rows=[]; best=None
    for pool in POOLS:
        x,mean,std=pool_scenes(csi,offsets,archive["iq_index"],frame,pool)
        x=x[valid]
        for arch in ARCHS:
            torch.manual_seed(SEED); rng=np.random.default_rng(SEED)
            model=make_model(arch,x.shape[2]).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=6e-4,weight_decay=5e-4)
            bestscore=-1; state=None; bestepoch=0; stale=0
            for epoch in range(1,EPOCHS+1):
                model.train(); sample=[]
                for _ in range(128):
                    c=int(rng.integers(4)); sample.append(int(rng.choice(by_class[c])))
                rng.shuffle(sample)
                for st in range(0,len(sample),BATCH):
                    ids=np.asarray(sample[st:st+BATCH]); xb=augment(torch.from_numpy(x[ids]).to(device))
                    yc=torch.as_tensor(y[ids],device=device,dtype=torch.long); yz=torch.from_numpy(zones[ids]).to(device)
                    a,b=model(xb); loss=F.cross_entropy(a,yc)+.8*F.binary_cross_entropy_with_logits(b,yz)
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                vm,_,_=score_model(model,x,val,y,zones,pts,centers,device); s=objective(vm)
                if s>bestscore:
                    bestscore=s;bestepoch=epoch;stale=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else: stale+=1
                if stale>=PATIENCE: break
            model.load_state_dict(state);metrics={}
            for part in ("val","test","blind"):
                ids=np.flatnonzero(parts==part);metrics[part],_,_=score_model(model,x,ids,y,zones,pts,centers,device)
            rec={"pool":pool,"architecture":arch,"parameters":sum(p.numel() for p in model.parameters()),"best_epoch":bestepoch,"validation_score":bestscore,"metrics":metrics}
            rows.append(rec)
            print(f"{pool}/{arch}: val={bestscore:.4f} acc={metrics['val']['count_accuracy']:.3f} occupancy={metrics['val']['occupancy_exact']:.3f} dist={metrics['val']['sentinel_mean_distance_m']:.3f}m epoch={bestepoch}",flush=True)
            if best is None or bestscore>best["validation_score"]: best={**rec,"state":state,"mean":mean,"std":std}
    report={"status":"complete","input":"All approved per-scene bursts sorted by raw IQ index and pooled into 32 equal-count time bins","pools":list(POOLS),"architectures":list(ARCHS),"split_unit":"disjoint scenes","selection":"Validation composite; Test and Blind remain held out","augmentation":["gain offset","feature noise","one-bin time roll","tone dropout"],"seed":SEED,"device":str(device),"elapsed_seconds":time.perf_counter()-start,"best":{k:v for k,v in best.items() if k not in ("state","mean","std")},"runs":rows}
    torch.save({"model_name":best["architecture"],"pool":best["pool"],"state":best["state"],"mean":best["mean"],"std":best["std"],"zone_coordinates_m":centers.tolist()},MODEL_PATH)
    JSON_PATH.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    import pandas as pd
    flat=[]
    for r in rows:
        z={"pool":r["pool"],"architecture":r["architecture"],"parameters":r["parameters"],"best_epoch":r["best_epoch"],"validation_score":r["validation_score"]}
        for part in ("val","test","blind"):
            for k in ("count_accuracy","count_within_one","count_mae","occupancy_exact","zone_macro_f1","sentinel_mean_distance_m","within_1m"):z[f"{part}_{k}"]=r["metrics"][part][k]
        flat.append(z)
    pd.DataFrame(flat).sort_values("validation_score",ascending=False).to_csv(CSV_PATH,index=False,encoding="utf-8-sig")
    print(json.dumps({"best":report["best"],"elapsed_seconds":report["elapsed_seconds"],"device":str(device),"checkpoint":str(MODEL_PATH)},ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":main()
