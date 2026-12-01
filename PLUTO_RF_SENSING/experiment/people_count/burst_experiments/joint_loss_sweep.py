"""Method study for joint count and location on the lightweight 1-CSI backbone."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch import nn
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_experiments as exp
from advanced_sweep import make_model,features,aug,objective
from train_unet import make_event_windows

SEEDS=(111,222,333)
VARIANTS=("baseline","count_location_consistency","distance_soft_targets","distance_plus_consistency")
EPOCHS,PATIENCE,BATCH,SAMPLES=24,6,32,384
CONSISTENCY_WEIGHT=.30
SPATIAL_SIGMA_M=.50
OUT_JSON=HERE/"joint_loss_results.json"
OUT_MODEL=HERE/"streaming_joint_loss_best.pt"

def infer_windows(models,x,seq,device):
    for m in models:m.eval()
    cp,zp=[],[]
    with torch.inference_mode():
        for st in range(0,len(seq),32):
            xb=torch.from_numpy(x[seq[st:st+32]]).to(device)
            out=[m(xb) for m in models]
            cp.append(np.mean([a.softmax(1).cpu().numpy() for a,b in out],axis=0))
            zp.append(np.mean([b.sigmoid().cpu().numpy() for a,b in out],axis=0))
    return np.concatenate(cp),np.concatenate(zp)

def latest_indices(ends,scene_id):
    ids=scene_id[ends]
    return np.asarray([np.flatnonzero(ids==sid)[-1] for sid in np.unique(ids)],dtype=np.int64)

def val_score(model,x,seq,ends,y,zones,scene_id,points,centers,device):
    cp,zp=infer_windows([model],x,seq,device);ix=latest_indices(ends,scene_id)
    return exp.score(cp[ix],zp[ix],ends[ix],y,zones,scene_id,points,centers)

def spatial_targets(hard,zone_centers):
    d=np.linalg.norm(zone_centers[:,None,:]-zone_centers[None,:,:],axis=2)
    kernel=np.exp(-.5*(d/SPATIAL_SIGMA_M)**2).astype(np.float32)
    soft=np.zeros_like(hard,dtype=np.float32)
    for row in range(len(hard)):
        active=np.flatnonzero(hard[row]>.5)
        if len(active):soft[row]=kernel[:,active].max(axis=1)
    return soft

def main():
    start=time.perf_counter();torch.set_num_threads(min(8,torch.get_num_threads()));device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archive,frame,csi,offsets,target,points,zone_points,people,split,scene_id,y,zones,burst_split,centers,_=exp.build_dataset();exp.POINTS,exp.CENTERS=points,centers
    x,mean,std=features(csi,offsets,frame,"detrended")
    seq,ends=make_event_windows(offsets,archive["iq_index"],length=1)
    event_split=np.asarray([frame.split.iloc[scene_id[i]] for i in ends])
    val_mask=event_split=="val";vseq,vend=seq[val_mask],ends[val_mask]
    train_scenes=np.flatnonzero((split=="train")&((offsets[1:]-offsets[:-1])>0))
    by_class={k:np.asarray([r for r in train_scenes if people[r]==k],dtype=np.int64) for k in range(4)}
    ntrain=len(train_scenes);pos=target[train_scenes].sum(0);pos_weight=torch.as_tensor((ntrain-pos)/np.maximum(pos,1),device=device,dtype=torch.float32)
    spatial=spatial_targets(target,centers)
    base=torch.load(HERE/"streaming_k1.pt",map_location="cpu",weights_only=False)
    all_runs=[]
    for variant in VARIANTS:
        members=[];states=[];epochs=[];seed_val_scores=[]
        for i,seed in enumerate(SEEDS):
            torch.manual_seed(seed+19000);rng=np.random.default_rng(seed+19000)
            model=make_model("residual_2d",x.shape[1]).to(device);model.load_state_dict(base["states"][i])
            opt=torch.optim.AdamW(model.parameters(),lr=9e-5,weight_decay=3e-4)
            best=-1.;best_state=None;best_epoch=0;stale=0
            for epoch in range(1,EPOCHS+1):
                model.train();picks=[]
                for _ in range(SAMPLES):
                    cls=int(rng.integers(4));row=int(rng.choice(by_class[cls]));lo,hi=map(int,offsets[row:row+2]);b=int(rng.integers(lo,hi));picks.append((row,b))
                rng.shuffle(picks)
                for st in range(0,SAMPLES,BATCH):
                    batch=picks[st:st+BATCH];rows=np.asarray([r for r,b in batch]);burst=np.asarray([b for r,b in batch]);xb=aug(torch.from_numpy(x[burst,None]).to(device))
                    yc=torch.as_tensor(people[rows],device=device,dtype=torch.long);hard=torch.from_numpy(target[rows]).to(device)
                    c,z=model(xb)
                    target_zone=torch.from_numpy(spatial[rows] if variant in ("distance_soft_targets","distance_plus_consistency") else target[rows]).to(device)
                    zone_loss=F.binary_cross_entropy_with_logits(z,target_zone,pos_weight=pos_weight)
                    loss=F.cross_entropy(c,yc)+.8*zone_loss
                    if variant in ("count_location_consistency","distance_plus_consistency"):
                        expected=(c.softmax(1)*torch.arange(4,device=device,dtype=c.dtype)[None]).sum(1)
                        consistency=((z.sigmoid().sum(1)-expected)/3).square().mean()
                        loss=loss+CONSISTENCY_WEIGHT*consistency
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                m=val_score(model,x,vseq,vend,y,zones,scene_id,points,centers,device);score=objective(m)
                if score>best:best=score;best_epoch=epoch;stale=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else:stale+=1
                if stale>=PATIENCE:break
            model.load_state_dict(best_state);members.append(model);states.append(best_state);epochs.append(best_epoch);seed_val_scores.append(best)
            print(f"{variant} seed={seed} best_epoch={best_epoch} val={best:.4f}",flush=True)
        metrics={}
        for part in ("val","test","blind"):
            part_ids=np.flatnonzero(event_split==part);cp,zp=infer_windows(members,x,seq[part_ids],device);part_ends=ends[part_ids];ix=latest_indices(part_ends,scene_id)
            metrics[part]=exp.score(cp[ix],zp[ix],part_ends[ix],y,zones,scene_id,points,centers)
        run={"variant":variant,"best_epochs":epochs,"seed_validation_scores":seed_val_scores,"validation_selection_score":objective(metrics["val"]),"metrics":metrics,"states":states}
        all_runs.append(run)
        print(f"{variant} VAL score={run['validation_selection_score']:.4f} blind={metrics['blind']['count_accuracy']:.3f}/{metrics['blind']['occupancy_exact']:.3f}/{metrics['blind']['sentinel_mean_distance_m']:.3f}m",flush=True)
    best=max(all_runs,key=lambda r:r["validation_selection_score"])
    torch.save({"model_name":"residual2d_1csi_count_zone_joint_loss","variant":best["variant"],"states":best["states"],"seeds":SEEDS,"feature":"detrended_log_amplitude","feature_mean":mean,"feature_std":std,"consistency_weight":CONSISTENCY_WEIGHT,"spatial_sigma_m":SPATIAL_SIGMA_M,"zone_coordinates_m":centers.tolist()},OUT_MODEL)
    previous=json.loads((HERE/"streaming_window_results.json").read_text(encoding="utf-8"))
    flat=[{k:v for k,v in r.items() if k!="states"} for r in all_runs]
    report={"status":"complete","purpose":"count and location methodology comparison with one lightweight CSI burst","backbone":"pretrained compact residual 2D CNN, one CSI; Mantis/TCN not used","split_unit":"scene-disjoint","selection":"Validation composite only; Test and Blind are reported after selection","losses":{"baseline":"count CE + 0.8 weighted hard-zone BCE","count_location_consistency":"baseline + 0.3 * normalized squared difference between expected count and summed zone probabilities","distance_soft_targets":f"count CE + 0.8 weighted zone BCE with Gaussian distance-softened zone targets (sigma={SPATIAL_SIGMA_M}m)","distance_plus_consistency":"distance-soft-target loss + count-location consistency"},"seeds":SEEDS,"device":str(device),"selected_variant":best["variant"],"best_checkpoint":str(OUT_MODEL),"selected_metrics":best["metrics"],"baseline_lightweight_1csi":{part:previous["results"]["1"]["latest_per_scene"][part] for part in ("val","test","blind")},"runs":flat,"elapsed_seconds":time.perf_counter()-start}
    OUT_JSON.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"selected":report["selected_variant"],"metrics":report["selected_metrics"],"all_variants":[{"variant":r["variant"],"val_score":r["validation_selection_score"],"test_distance":r["metrics"]["test"]["sentinel_mean_distance_m"],"blind_distance":r["metrics"]["blind"]["sentinel_mean_distance_m"],"blind_count_accuracy":r["metrics"]["blind"]["count_accuracy"]} for r in flat],"elapsed_seconds":report["elapsed_seconds"],"checkpoint":str(OUT_MODEL)},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":main()
