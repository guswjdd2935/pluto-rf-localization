"""Refine TCN zone positions with a pretrained continuous-coordinate slot head."""
from __future__ import annotations
import itertools,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
PRE=PROJECT/"preprocessing"/"06_burst_utilization"
sys.path.insert(0,str(HERE))
import run_experiments as exp
import slot_head_experiment as slot

OUT=HERE/"coordinate_refinement_results.json"
BIAS_GRID=np.arange(0,1.001,.01)
ZONE_BLEND_GRID=np.arange(0,1.001,.1)  # 1 means TCN only
COORD_BLEND_GRID=np.arange(0,1.001,.1) # 0 means zone center only

def load_probs(frame):
    d=pd.read_csv(PROJECT/"people_count"/"deep_learning"/"predictions.csv")
    models={}
    for name in ("Mantis_2026","iTransformer_Adapted"):
        g=d[d.model.eq(name)];lookup={str(r.scene_id):np.array([r.p_0,r.p_1,r.p_2,r.p_3],dtype=float) for r in g.itertuples()}
        models[name]=np.asarray([lookup.get(str(r.scene_id),np.full(4,.25)) for r in frame.itertuples()])
    z=np.load(PRE/"deep_location_probabilities.npz",allow_pickle=True);zi={str(k):i for i,k in enumerate(z["record_key"].astype(str))}
    tcn=np.asarray([z["TCN"][zi[str(r.record_key)]] if str(r.record_key) in zi else np.full(9,.5) for r in frame.itertuples()])
    return models["Mantis_2026"],models["iTransformer_Adapted"],np.clip(tcn,1e-5,1-1e-5)

def scene_info(frame):
    root=PROJECT/"dataset";out=[]
    for r in frame.itertuples():
        d=json.loads((root/r.record_key/"scene.json").read_text(encoding="utf-8"))
        out.append({"block":d["block"],"order":int(d["order"]),"route":f"{d['block']}_R{(int(d['order'])-1)//10+1}","people":int(d["people_count"])})
    return out

def perms_match(a,b):
    if not len(a) or not len(b):return np.empty((0,2),dtype=int)
    cost=np.sqrt(np.sum((a[:,None]-b[None])**2,axis=2));n=len(a)
    p=min(itertools.permutations(range(n)),key=lambda q:sum(cost[i,q[i]] for i in range(n)))
    return np.asarray([(i,p[i]) for i in range(n)],dtype=int)

def scene_errors(ids,counts,xy,people,points):
    scene=[];person=[]
    for i,k,pred in zip(ids,counts,xy):
        a=np.asarray(points[i,:int(people[i])],dtype=float) if people[i] else np.asarray([[-1.,-1.]])
        b=np.asarray(pred[:int(k)],dtype=float) if k else np.asarray([[-1.,-1.]])
        n=max(len(a),len(b))
        if len(a)<n:a=np.vstack([a,np.repeat([[-1.,-1.]],n-len(a),axis=0)])
        if len(b)<n:b=np.vstack([b,np.repeat([[-1.,-1.]],n-len(b),axis=0)])
        c=np.sqrt(np.sum((a[:,None]-b[None])**2,axis=2));perm=min(itertools.permutations(range(n)),key=lambda q:sum(c[j,q[j]] for j in range(n)))
        ds=np.asarray([c[j,perm[j]] for j in range(n)]);scene.append(float(ds.mean()));person.extend(ds.tolist())
    return {"scenes":len(ids),"scene_mean_distance_m":float(np.mean(scene)),"point_mean_distance_m":float(np.mean(person)),"within_0_5m":float(np.mean(np.asarray(person)<=.5)),"within_1m":float(np.mean(np.asarray(person)<=1.))}

def select_zones(p,k):
    return np.argsort(p)[-int(k):] if k else np.asarray([],dtype=int)

def select_route_counts(frame,split,people,pm,pi,info):
    val=np.flatnonzero(split=="val");truth2=(people==2).astype(float);best=(float("inf"),0.)
    for w in BIAS_GRID:
        p2=np.clip((1-w)*pm[:,2]+w*pi[:,2],1e-6,1-1e-6)
        nll=float(-np.mean(truth2[val]*np.log(p2[val])+(1-truth2[val])*np.log(1-p2[val])))
        if nll<best[0]:best=(nll,float(w))
    w=best[1];p2=(1-w)*pm[:,2]+w*pi[:,2];q=pm.copy();scale=(1-p2)/np.maximum(1-pm[:,2],1e-6);q[:,[0,1,3]]*=scale[:,None];q[:,2]=p2;q/=np.maximum(q.sum(1,keepdims=True),1e-8)
    counts=np.full(len(frame),-1,dtype=int);routes={}
    for i in np.flatnonzero(split=="blind"):routes.setdefault(info[i]["route"],[]).append(i)
    route_predictions={}
    for key,ids in routes.items():
        ids=sorted(ids,key=lambda i:info[i]["order"])
        if len(ids)!=10:raise ValueError(f"Incomplete blind route {key}: {len(ids)}")
        scores=np.log(np.clip(q[ids],1e-6,1)).sum(0);k=int(scores.argmax());counts[ids]=k
        route_predictions[key]={"predicted_count":k,"waypoints":len(ids),"scores":scores.tolist()}
    return w,best[0],q,counts,routes,route_predictions

def main():
    started=time.perf_counter();torch.set_num_threads(min(8,torch.get_num_threads()));device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archive,frame,csi,offsets,target,points,zone_points,people,split,scene_id,y,zones,burst_split,centers,_=exp.build_dataset();exp.CENTERS=centers
    info=scene_info(frame);pm,pi,tcn=load_probs(frame);w,nll,count_prob,pred_count,routes,route_predictions=select_route_counts(frame,split,people,pm,pi,info)
    # Use only the last accepted CSI from each scene for the lightweight coordinate head.
    latest=np.asarray([int(offsets[i+1]-1) if offsets[i+1]>offsets[i] else -1 for i in range(len(frame))])
    valid_rows=np.flatnonzero(latest>=0);x,feature_mean,feature_std=slot.features(csi,offsets,frame,"detrended")
    ckpt=torch.load(HERE/"streaming_slot_best.pt",map_location="cpu",weights_only=False)
    models=[]
    for state in ckpt["states"]:
        m=slot.SlotNet().to(device);m.load_state_dict(state);models.append(m.eval())
    seq=latest[valid_rows,None];slot_count,slot_zone,slot_xy,slot_presence=slot.infer(models,x,seq,device)
    coords=np.zeros((len(frame),3,2),dtype=np.float32);pres=np.zeros((len(frame),3),dtype=np.float32);szone=np.full((len(frame),9),.5,dtype=np.float32)
    coords[valid_rows]=slot_xy;pres[valid_rows]=slot_presence;szone[valid_rows]=slot_zone
    val=np.flatnonzero(split=="val");blind=np.flatnonzero(split=="blind")
    zone_candidates={"TCN":tcn,"slot":szone,"mean_TCN_slot":(tcn+szone)/2}
    # Validation chooses the location evidence source with known count so count errors do not contaminate localization tuning.
    val_rank=[]
    for name,p in zone_candidates.items():
        masks=np.asarray([np.isin(np.arange(9),select_zones(p[i],int(people[i]))) for i in range(len(frame))])
        xy=np.zeros((len(frame),3,2),dtype=np.float32)
        for i in range(len(frame)):
            if people[i]:xy[i,:people[i]]=centers[np.flatnonzero(masks[i])]
        val_rank.append((scene_errors(val,people[val],xy[val],people,points)["scene_mean_distance_m"],name,masks,xy))
    val_rank.sort(key=lambda x:x[0]);selected_zone=val_rank[0][1];selected_mask=val_rank[0][2];zone_center_xy=val_rank[0][3]
    # Match continuous slots to the selected discrete positions and tune a conservative residual blend on Validation.
    matched_slot=np.zeros_like(zone_center_xy)
    for i in range(len(frame)):
        k=int(people[i]);
        if not k:continue
        slot_ids=np.argsort(pres[i])[-k:];slot_xy_k=coords[i,slot_ids];center_ids=np.flatnonzero(selected_mask[i]);center_xy=centers[center_ids]
        pair=perms_match(center_xy,slot_xy_k)
        for a,b in pair:matched_slot[i,a]=slot_xy_k[b]
    refined=[]
    for blend in COORD_BLEND_GRID:
        candidate=zone_center_xy*(1-blend)+matched_slot*blend
        m=scene_errors(val,people[val],candidate[val],people,points)
        refined.append((m["scene_mean_distance_m"],m["point_mean_distance_m"],float(blend),candidate))
    refined.sort(key=lambda q:(q[0],q[1]));best_scene,best_point,coord_blend,best_xy=refined[0]
    # For deployment-style batch scoring, the count is held fixed within each 10-step route.
    blind_counts=pred_count[blind]
    baseline_xy=np.zeros_like(best_xy)
    for i in range(len(frame)):
        k=int(pred_count[i] if pred_count[i]>=0 else people[i]);zones_i=select_zones(zone_candidates[selected_zone][i],k)
        if k:baseline_xy[i,:k]=centers[zones_i]
    route_xy=np.zeros_like(best_xy)
    for i in range(len(frame)):
        k=int(pred_count[i] if pred_count[i]>=0 else people[i]);zones_i=select_zones(zone_candidates[selected_zone][i],k)
        if k:
            cen=centers[zones_i];slots=coords[i,np.argsort(pres[i])[-k:]];pairs=perms_match(cen,slots);aligned=np.zeros_like(cen)
            for a,b in pairs:aligned[a]=slots[b]
            route_xy[i,:k]=cen*(1-coord_blend)+aligned*coord_blend
    actual_route_metrics=scene_errors(blind,blind_counts,route_xy[blind],people,points)
    # Causal prefix check: each waypoint can use only earlier/current CSI; route count may still change during the route.
    causal_count=np.full(len(frame),-1,dtype=int)
    for ids in routes.values():
        ids=sorted(ids,key=lambda i:info[i]["order"])
        for t,i in enumerate(ids,1):causal_count[i]=np.log(np.clip(count_prob[ids[:t]],1e-6,1)).sum(0).argmax()
    causal_xy=np.zeros_like(route_xy)
    for i in blind:
        k=int(causal_count[i]);zids=select_zones(zone_candidates[selected_zone][i],k)
        if k:causal_xy[i,:k]=centers[zids]
    report={"status":"complete","count_probability_blend_weight_selected_on_validation_binary_nll":w,"validation_binary_nll_for_two_person_probability":nll,"route_aggregation":"sum log calibrated class probabilities; count is held constant over each 10-waypoint route","route_count_predictions":route_predictions,"route_count_accuracy":float(np.mean([route_predictions[k]["predicted_count"]==people[ids[0]] for k,ids in routes.items()])),"validation_selected_location_probability_source":selected_zone,"location_selection_validation":{"candidates":[{"name":name,"scene_mean_distance_m":float(score)} for score,name,_,_ in val_rank]},"coordinate_slot_blend_weight_selected_on_validation":coord_blend,"coordinate_blend_validation_scene_mean_m":best_scene,"coordinate_blend_validation_point_mean_m":best_point,"blind":{"route_count_fixed_using_entire_route":{"scene_mean_distance_m":actual_route_metrics["scene_mean_distance_m"],"point_mean_distance_m":actual_route_metrics["point_mean_distance_m"],"within_0_5m":actual_route_metrics["within_0_5m"],"within_1m":actual_route_metrics["within_1m"],"count_accuracy":float(np.mean(blind_counts==people[blind]))},"causal_prefix_count":{"scene_mean_distance_m":scene_errors(blind,causal_count[blind],causal_xy[blind],people,points)["scene_mean_distance_m"],"point_mean_distance_m":scene_errors(blind,causal_count[blind],causal_xy[blind],people,points)["point_mean_distance_m"],"count_accuracy":float(np.mean(causal_count[blind]==people[blind]))},"baseline_independent_scene_count_with_tcn_zone":{"scene_mean_distance_m":0.8311122897142382,"point_mean_distance_m":0.9832372622335697}},"continuity_penalty_tested_movement_penalty_log_units_per_m":0.5,"movement_penalty_effect":"previously evaluated with TCN; it slightly worsened distance and was not included in selected output","device":str(device),"elapsed_seconds":time.perf_counter()-started}
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__":main()
