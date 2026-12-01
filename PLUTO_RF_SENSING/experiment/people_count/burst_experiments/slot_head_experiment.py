"""Attach WiRiS-inspired joint count/coordinate slots to the lightweight 1-CSI net."""
from __future__ import annotations
import itertools,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_experiments as exp
from advanced_sweep import features,aug,objective
from train_unet import make_event_windows

ROOM_M=2.5
SEEDS=(111,222,333)
COORD_WEIGHTS=(0.5,1.0,2.0,4.0)
EPOCHS,PATIENCE,BATCH,SAMPLES=30,7,32,384
OUT_JSON=HERE/"slot_head_results.json"
OUT_MODEL=HERE/"streaming_slot_best.pt"

class SlotHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(192,96),nn.GELU(),nn.Dropout(.2))
        self.count=nn.Linear(96,4)
        self.zone=nn.Linear(96,9)
        self.coordinates=nn.Linear(96,6)
        self.presence=nn.Linear(96,3)
    def forward(self,x):
        h=self.shared(x)
        return self.count(h),self.zone(h),self.coordinates(h).sigmoid().reshape(-1,3,2),self.presence(h)

class SlotNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Same compact 2-D residual feature extractor as the 1-CSI model.
        self.stem=nn.Sequential(nn.Conv2d(2,24,3,padding=1),nn.GroupNorm(6,24),nn.GELU())
        self.down1=nn.Sequential(nn.Conv2d(24,48,3,stride=2,padding=1),nn.GroupNorm(8,48),nn.GELU())
        self.block1=nn.Sequential(nn.Conv2d(48,48,3,padding=1,bias=False),nn.GroupNorm(8,48),nn.GELU(),nn.Conv2d(48,48,3,padding=1,bias=False),nn.GroupNorm(8,48))
        self.down2=nn.Sequential(nn.Conv2d(48,96,3,stride=2,padding=1),nn.GroupNorm(8,96),nn.GELU())
        self.block2=nn.Sequential(nn.Conv2d(96,96,3,padding=2,dilation=2,bias=False),nn.GroupNorm(8,96),nn.GELU(),nn.Conv2d(96,96,3,padding=1,bias=False),nn.GroupNorm(8,96))
        self.head=SlotHeads()
    def forward(self,x):
        z=self.stem(x.transpose(1,2))
        z=self.down1(z);z=F.gelu(self.block1(z)+z)
        z=self.down2(z);z=F.gelu(self.block2(z)+z)
        pooled=torch.cat([z.mean((2,3)),z.amax((2,3))],dim=1)
        return self.head(pooled)

def transfer(model,state):
    missing=model.load_state_dict(state,strict=False)
    allowed={"head.coordinates.weight","head.coordinates.bias","head.presence.weight","head.presence.bias"}
    if set(missing.missing_keys)!=allowed or missing.unexpected_keys:
        raise RuntimeError(f"Unexpected pretrained mismatch: {missing}")

def matched_targets(pred_xy,target_xy,count):
    """Return a permutation-invariant slot assignment; k<=3 so exhaustive matching is tiny."""
    batch=len(pred_xy);slot_target=torch.zeros((batch,3),device=pred_xy.device,dtype=pred_xy.dtype)
    coord_terms=[]
    for b in range(batch):
        k=int(count[b].item())
        if k==0:continue
        truth=target_xy[b,:k]
        cost=torch.cdist(pred_xy[b].detach(),truth.detach()).cpu().numpy()
        choice=min(itertools.permutations(range(3),k),key=lambda perm:sum(float(cost[perm[j],j]) for j in range(k)))
        slot_ids=torch.as_tensor(choice,device=pred_xy.device,dtype=torch.long)
        person_ids=torch.arange(k,device=pred_xy.device)
        slot_target[b,slot_ids]=1
        coord_terms.append(F.smooth_l1_loss(pred_xy[b,slot_ids],truth[person_ids],beta=.04,reduction="none").mean())
    loc_loss=torch.stack(coord_terms).mean() if coord_terms else pred_xy.sum()*0
    return slot_target,loc_loss

def infer(models,x,seq,device):
    for model in models:model.eval()
    counts,zones,coords,presence=[],[],[],[]
    with torch.inference_mode():
        for st in range(0,len(seq),32):
            xb=torch.from_numpy(x[seq[st:st+32]]).to(device)
            outputs=[model(xb) for model in models]
            counts.append(np.mean([o[0].softmax(1).cpu().numpy() for o in outputs],axis=0))
            zones.append(np.mean([o[1].sigmoid().cpu().numpy() for o in outputs],axis=0))
            coords.append(np.mean([o[2].cpu().numpy() for o in outputs],axis=0)*ROOM_M)
            presence.append(np.mean([o[3].sigmoid().cpu().numpy() for o in outputs],axis=0))
    return tuple(np.concatenate(v) for v in (counts,zones,coords,presence))

def point_distances(actual_count,actual,pred_count,pred):
    a=actual[:actual_count].astype(float) if actual_count else np.array([[-1.,-1.]])
    p=pred[:pred_count].astype(float) if pred_count else np.array([[-1.,-1.]])
    n=max(len(a),len(p))
    if len(a)<n:a=np.vstack([a,np.repeat([[-1.,-1.]],n-len(a),axis=0)])
    if len(p)<n:p=np.vstack([p,np.repeat([[-1.,-1.]],n-len(p),axis=0)])
    cost=np.linalg.norm(a[:,None]-p[None,:],axis=2)
    perm=min(itertools.permutations(range(n)),key=lambda q:sum(cost[i,q[i]] for i in range(n)))
    return np.asarray([cost[i,perm[i]] for i in range(n)])

def metrics(output,ids,y,zones,points,scene_ids):
    cp,zp,xy,ps=output
    pred_count=cp.argmax(1)
    pred_zone=np.zeros((len(ids),9),bool)
    predicted_points=[];distances=[]
    for j,c in enumerate(pred_count):
        if c:pred_zone[j,np.argsort(zp[j])[-int(c):]]=True
        slots=np.argsort(ps[j])[-int(c):] if c else np.array([],dtype=int)
        pred=xy[j,slots]
        predicted_points.append(pred)
        distances.append(point_distances(int(y[ids[j]]),points[scene_ids[ids[j]]],int(c),pred))
    truth=zones[ids].astype(bool)
    tp=np.logical_and(pred_zone,truth).sum(0);fp=np.logical_and(pred_zone,~truth).sum(0);fn=np.logical_and(~pred_zone,truth).sum(0)
    f1=2*tp/np.maximum(2*tp+fp+fn,1)
    support=np.bincount(y[ids],minlength=4);recall=np.array([np.mean(pred_count[y[ids]==k]==k) if support[k] else 0 for k in range(4)])
    flat=np.concatenate(distances)
    return {"scenes":int(len(ids)),"count_accuracy":float(np.mean(pred_count==y[ids])),"count_balanced_accuracy":float(recall[support>0].mean()),"count_within_one":float(np.mean(np.abs(pred_count-y[ids])<=1)),"count_mae":float(np.mean(np.abs(pred_count-y[ids]))),"count_recall":recall.tolist(),"occupancy_exact":float(np.all(pred_zone==truth,axis=1).mean()),"zone_macro_f1":float(f1.mean()),"zone_micro_f1":float(2*tp.sum()/max(2*tp.sum()+fp.sum()+fn.sum(),1)),"empty_recall":float(np.mean(pred_count[y[ids]==0]==0)) if np.any(y[ids]==0) else None,"sentinel_mean_distance_m":float(np.mean([d.mean() for d in distances])),"sentinel_point_distance_m":float(flat.mean()),"within_0_5m":float(np.mean(flat<=.5)),"within_1m":float(np.mean(flat<=1.))}

def selection(m):
    return .20*m["count_balanced_accuracy"]+.25*m["occupancy_exact"]+.15*m["zone_macro_f1"]+.20*m["within_1m"]+.20*max(0.,1.-m["sentinel_mean_distance_m"]/2.)

def main():
    started=time.perf_counter();torch.set_num_threads(min(8,torch.get_num_threads()));device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archive,frame,csi,offsets,target,points,zone_points,people,split,scene_id,y,zones,burst_split,centers,_=exp.build_dataset();exp.POINTS,exp.CENTERS=points,centers
    valid=np.flatnonzero(offsets[1:]>offsets[:-1]);x,mean,std=features(csi,offsets,frame,"detrended")
    seq,ends=make_event_windows(offsets,archive["iq_index"],length=1);event_split=np.asarray([frame.split.iloc[scene_id[i]] for i in ends]);vseq,vend=seq[event_split=="val"],ends[event_split=="val"]
    base=torch.load(HERE/"streaming_k1.pt",map_location="cpu",weights_only=False);base_states=base["states"]
    train_rows=np.flatnonzero((split=="train")&((offsets[1:]-offsets[:-1])>=1));byclass={k:train_rows[people[train_rows]==k] for k in range(4)}
    # The finite source coordinates are scene annotations; NaNs mark unused slots.
    safe_points=np.nan_to_num(points,nan=0.)/ROOM_M
    candidates=[]
    for coord_weight in COORD_WEIGHTS:
        members=[];states=[];epochs=[];val_parts=[]
        for member,seed in enumerate(SEEDS):
            torch.manual_seed(seed+7000);rng=np.random.default_rng(seed+7000)
            model=SlotNet().to(device);transfer(model,base_states[member])
            base_params=[p for n,p in model.named_parameters() if not n.startswith("head.coordinates") and not n.startswith("head.presence")]
            new_params=[p for n,p in model.named_parameters() if n.startswith("head.coordinates") or n.startswith("head.presence")]
            opt=torch.optim.AdamW([{"params":base_params,"lr":8e-5},{"params":new_params,"lr":5e-4}],weight_decay=3e-4)
            best=-1.;best_state=None;best_epoch=0;stale=0
            for epoch in range(1,EPOCHS+1):
                model.train();picks=[]
                for _ in range(SAMPLES):
                    cls=int(rng.integers(4));row=int(rng.choice(byclass[cls]));lo,hi=map(int,offsets[row:row+2]);b=int(rng.integers(lo,hi));picks.append((row,b))
                rng.shuffle(picks)
                for st in range(0,SAMPLES,BATCH):
                    batch=picks[st:st+BATCH];burst=np.asarray([v for _,v in batch]);rows=np.asarray([r for r,_ in batch]);xb=aug(torch.from_numpy(x[burst,None]).to(device))
                    yc=torch.as_tensor(people[rows],device=device,dtype=torch.long);zt=torch.from_numpy(target[rows]).to(device);pt=torch.from_numpy(safe_points[rows]).to(device)
                    oc,oz,oxy,op=model(xb);presence_t,loc_loss=matched_targets(oxy,pt,yc)
                    count_prob=oc.softmax(1);expected=(count_prob*torch.arange(4,device=device,dtype=count_prob.dtype)[None]).sum(1)
                    consistency=((op.sigmoid().sum(1)-expected)/3).square().mean()
                    loss=F.cross_entropy(oc,yc)+.5*F.binary_cross_entropy_with_logits(oz,zt)+coord_weight*loc_loss+.5*F.binary_cross_entropy_with_logits(op,presence_t)+.2*consistency
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                pred=infer([model],x,vseq,device)
                # For window-level scoring, pass the scene row for each validation event.
                val_metric=metrics_windows(pred,vend,y,zones,points,scene_id)
                score=selection(val_metric)
                if score>best:best=score;best_epoch=epoch;stale=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else:stale+=1
                if stale>=PATIENCE:break
            model.load_state_dict(best_state);members.append(model);states.append(best_state);epochs.append(best_epoch)
            print(f"lambda_coord={coord_weight:g} seed={seed} best_epoch={best_epoch} val_score={best:.4f}",flush=True)
        val_ids=np.flatnonzero(event_split=="val");val_pred=infer(members,x,seq[val_ids],device)
        vm=metrics_windows(val_pred,ends[val_ids],y,zones,points,scene_id)
        candidates.append({"coordinate_weight":coord_weight,"validation_score":selection(vm),"best_epochs":epochs,"val_metrics":vm,"states":states})
    best=max(candidates,key=lambda a:a["validation_score"])
    best_models=[]
    for state in best["states"]:
        m=SlotNet();m.load_state_dict(state);best_models.append(m.to(device))
    metrics_by_split={};latest_metrics={}
    for part in ("val","test","blind"):
        ids=np.flatnonzero(event_split==part);pred=infer(best_models,x,seq[ids],device);metrics_by_split[part]=metrics_windows(pred,ends[ids],y,zones,points,scene_id)
        ends_part=ends[ids];sids=scene_id[ends_part];latest=np.asarray([np.flatnonzero(sids==sid)[-1] for sid in np.unique(sids)])
        latest_metrics[part]=metrics_windows(tuple(a[latest] for a in pred),ends_part[latest],y,zones,points,scene_id)
    torch.save({"model_name":"residual2d_1csi_coordinate_slots","states":best["states"],"seeds":SEEDS,"coordinate_weight":best["coordinate_weight"],"feature":"detrended_log_amplitude","feature_mean":mean,"feature_std":std,"room_side_m":ROOM_M,"max_people":3,"zone_coordinates_m":centers.tolist()},OUT_MODEL)
    previous=json.loads((HERE/"streaming_window_results.json").read_text(encoding="utf-8"))
    report={"status":"complete","method":"single accepted CSI; pretrained compact residual-2D backbone; joint count, auxiliary zones, 3 permutation-invariant coordinate slots and presence scores","matching":"exhaustive Hungarian-equivalent minimum assignment for at most 3 targets","loss":"count CE + 0.5 zone BCE + lambda*matched SmoothL1 coordinate + 0.5 slot-presence BCE + 0.2 count/slot consistency","lambda_sweep":COORD_WEIGHTS,"selected_lambda_by_validation":best["coordinate_weight"],"split":"scene-disjoint","seeds":SEEDS,"device":str(device),"validation_metrics":best["val_metrics"],"all_event_metrics":metrics_by_split,"latest_per_scene_metrics":latest_metrics,"baseline_lightweight_single_csi":{part:previous["results"]["1"]["latest_per_scene"][part] for part in ("val","test","blind")},"checkpoint":str(OUT_MODEL),"elapsed_seconds":time.perf_counter()-started}
    OUT_JSON.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"selected_lambda":report["selected_lambda_by_validation"],"latest":latest_metrics,"baseline":report["baseline_lightweight_single_csi"],"elapsed_seconds":report["elapsed_seconds"],"checkpoint":str(OUT_MODEL)},ensure_ascii=False,indent=2),flush=True)

def metrics_windows(output,ends,y,zones,points,scene_id):
    cp,zp,xy,ps=output;rows=scene_id[ends]
    # Adapt labels and point indexing to window rows while preserving duplicate 2-sec events.
    local_y=y[ends];local_zones=zones[ends]
    pp=np.zeros((len(rows),3,2),dtype=np.float32)
    for j,r in enumerate(rows):pp[j]=points[r]
    local_scene=np.arange(len(rows),dtype=np.int64)
    return metrics(output,np.arange(len(rows)),local_y,local_zones,pp,local_scene)

if __name__=="__main__":main()
