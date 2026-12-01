"""Route-level people counting and continuity-constrained CSI occupancy decoding."""
from __future__ import annotations
import itertools,json,sys,time,math
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
PRE=PROJECT/"preprocessing"/"06_burst_utilization"
sys.path.insert(0,str(HERE))
import run_experiments as exp

PRIMARY_LAMBDA=0.50  # log-emission units per meter of minimum matched movement
COUNT_BIASES=(-0.5,0.0,0.5)
ZONE_EVIDENCE_WEIGHTS=(0.0,0.05,0.1,0.2,0.4)
REPORT=HERE/"route_tracking_results.json"
PREDICTIONS=HERE/"route_tracking_blind_predictions.csv"
SENTINEL=np.array([-1.,-1.])

def load_probabilities(frame):
    cnt=pd.read_csv(PROJECT/"people_count"/"deep_learning"/"predictions.csv")
    cnt=cnt[cnt.model.eq("Mantis_2026")]
    count={str(r.scene_id):np.array([r.p_0,r.p_1,r.p_2,r.p_3],dtype=float) for r in cnt.itertuples()}
    sources={}
    for path in ("classical_location_probabilities.npz","deep_location_probabilities.npz","foundation_location_probabilities.npz"):
        z=np.load(PRE/path,allow_pickle=True);zi={str(key):i for i,key in enumerate(z["record_key"].astype(str))}
        for name in z.files:
            if name in {"record_key","split"}:continue
            sources[name]=({key:i for key,i in zi.items()},z[name])
    count_p=[];zone_p={name:[] for name in sources}
    missing=[]
    for r in frame.itertuples():
        key=str(r.scene_id)
        if key not in count or any(str(r.record_key) not in source[0] for source in sources.values()):
            missing.append(key);count_p.append(np.full(4,.25))
            for name in zone_p:zone_p[name].append(np.full(9,.5))
        else:
            count_p.append(count[key])
            for name,(lookup,values) in sources.items():
                zone_p[name].append(values[lookup[str(r.record_key)]])
    if any(key.startswith("B") for key in missing):raise ValueError(f"Missing Blind probability rows: {missing}")
    return np.asarray(count_p),{k:np.clip(np.asarray(v),1e-5,1-1e-5) for k,v in zone_p.items()}

def scene_data(frame):
    base=PROJECT/"dataset";info=[]
    for row in frame.itertuples():
        d=json.loads((base/row.record_key/"scene.json").read_text(encoding="utf-8"))
        info.append({"order":int(d["order"]),"block":str(d["block"]),"run_id":str(d["run_id"]),"kind":str(d["kind"]),"route":f"{d['block']}_R{(int(d['order'])-1)//10+1}","points":[(float(p["x_m"]),float(p["y_m"])) for p in d["planned_positions_m"]]})
    return info

def occupancy(count,zone_probs):
    out=np.zeros(9,dtype=bool)
    if count:out[np.argsort(zone_probs)[-count:]]=True
    return out

def count_zone_evidence(zone_probs):
    logits=np.log(zone_probs/(1-zone_probs));ev=np.zeros((len(zone_probs),4),dtype=float)
    for k in range(1,4):ev[:,k]=np.sort(logits,axis=1)[:,-k:].sum(1)
    return ev

def move_cost(states,centers):
    k=len(states[0]) if states else 0
    if k==0:return np.zeros((1,1),dtype=float)
    cost=np.zeros((len(states),len(states)),dtype=np.float32)
    perms=list(itertools.permutations(range(k)))
    for i,a in enumerate(states):
        pa=centers[list(a)]
        for j,b in enumerate(states):
            pb=centers[list(b)]
            cost[i,j]=min(sum(math.sqrt(float(np.sum((pa[q]-pb[p[q]])**2))) for q in range(k))/k for p in perms)
    return cost

def viterbi(route_ids,zone_probs,count,centers,penalty):
    states=list(itertools.combinations(range(9),count)) if count else [()]
    masks=np.zeros((len(states),9),dtype=bool)
    for i,s in enumerate(states):masks[i,list(s)]=True
    probs=np.clip(zone_probs[route_ids],1e-5,1-1e-5)
    logits=np.log(probs/(1-probs))
    # The Bernoulli empty-state term is common to all states at one time step.
    emission=np.sum(logits[:,None,:]*masks[None,:,:],axis=2)
    transition=move_cost(states,centers)
    dp=emission[0].copy();backs=[]
    for t in range(1,len(route_ids)):
        values=dp[:,None]-penalty*transition
        back=values.argmax(axis=0);dp=values[back,np.arange(len(states))]+emission[t]
        backs.append(back)
    path=[int(dp.argmax())]
    for back in reversed(backs):path.append(int(back[path[-1]]))
    path=path[::-1]
    return np.asarray([masks[i] for i in path]),[states[i] for i in path]

def coords_for(mask,centers):return centers[np.flatnonzero(mask)]

def distance(actual_count,actual,pred_count,pred):
    a=np.asarray(actual[:actual_count],dtype=float) if actual_count else SENTINEL[None]
    b=np.asarray(pred[:pred_count],dtype=float) if pred_count else SENTINEL[None]
    n=max(len(a),len(b))
    if len(a)<n:a=np.vstack([a,np.repeat(SENTINEL[None],n-len(a),axis=0)])
    if len(b)<n:b=np.vstack([b,np.repeat(SENTINEL[None],n-len(b),axis=0)])
    delta=a[:,None]-b[None];c=np.sqrt(np.sum(delta*delta,axis=2))
    perm=min(itertools.permutations(range(n)),key=lambda p:sum(c[i,p[i]] for i in range(n)))
    return np.asarray([c[i,perm[i]] for i in range(n)])

def metrics(rows,pred_count,pred_zone,people,points):
    ids=np.asarray(rows,dtype=int);pc=np.asarray(pred_count,dtype=int);pz=np.asarray(pred_zone,dtype=bool);truth=people[ids]
    ds=[distance(int(people[i]),points[i],int(c),coords_for(z,exp.CENTERS)) for i,c,z in zip(ids,pc,pz)]
    flat=np.concatenate(ds);tp=(pz & exp.TARGET[ids].astype(bool)).sum(0);fp=(pz & ~exp.TARGET[ids].astype(bool)).sum(0);fn=(~pz & exp.TARGET[ids].astype(bool)).sum(0)
    f1=2*tp/np.maximum(2*tp+fp+fn,1)
    return {"scenes":len(ids),"count_accuracy":float(np.mean(pc==truth)),"count_mae":float(np.mean(abs(pc-truth))),"occupancy_exact":float(np.all(pz==exp.TARGET[ids].astype(bool),axis=1).mean()),"zone_macro_f1":float(f1.mean()),"scene_mean_distance_m":float(np.mean([x.mean() for x in ds])),"point_mean_distance_m":float(flat.mean()),"within_0_5m":float(np.mean(flat<=.5)),"within_1m":float(np.mean(flat<=1.))}

def main():
    print("loading cached CSI metadata and labels",flush=True)
    started=time.perf_counter();archive,frame,csi,offsets,target,points,zone_points,people,split,scene_id,y,zones,burst_split,centers,_=exp.build_dataset();exp.CENTERS=centers;exp.TARGET=target
    print("loading trained count and occupancy probabilities",flush=True)
    count_p,zone_models=load_probabilities(frame);info=scene_data(frame);blind=np.flatnonzero(split=="blind");val=np.flatnonzero(split=="val")
    val_count=np.eye(4,dtype=np.float32)[people[val]]
    conditional=[]
    for name,p in zone_models.items():
        met=exp.score(val_count,p[val],val,people,target,np.arange(len(frame)),points,centers)
        conditional.append((met["sentinel_mean_distance_m"],-met["occupancy_exact"],name,met))
    conditional.sort(key=lambda q:(q[0],q[1]));top_names=[q[2] for q in conditional[:4]]
    candidates={name:zone_models[name] for name in top_names}
    def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-15,15)))
    for n,a_name in enumerate(top_names):
        for b_name in top_names[n+1:]:
            a=np.clip(zone_models[a_name],1e-5,1-1e-5);b=np.clip(zone_models[b_name],1e-5,1-1e-5)
            candidates[f"prob_mean:{a_name}+{b_name}"]=(a+b)/2
            la=np.log(a/(1-a));lb=np.log(b/(1-b));candidates[f"logit_mean:{a_name}+{b_name}"]=sigmoid((la+lb)/2)
    candidates["prob_mean:top4"]=np.mean([zone_models[n] for n in top_names],axis=0)
    candidates["logit_mean:top4"]=sigmoid(np.mean([np.log(np.clip(zone_models[n],1e-5,1-1e-5)/(1-np.clip(zone_models[n],1e-5,1-1e-5))) for n in top_names],axis=0))
    zone_models=candidates
    bias_vectors=list(itertools.product(COUNT_BIASES,repeat=4));ranked=[]
    val_groups={}
    for i in val:val_groups.setdefault(info[i]["run_id"],[]).append(i)
    for key,ids in val_groups.items():
        if len(set(people[ids].tolist()))!=1:raise ValueError(f"Validation count changes within run {key}")
    # Select a decoder under the same fixed-count-per-sequence assumption, using only Validation runs.
    for name,p in zone_models.items():
        evidence=count_zone_evidence(p)
        for alpha in ZONE_EVIDENCE_WEIGHTS:
            base=np.log(np.clip(count_p[val],1e-6,1))+alpha*evidence[val]
            for bias in bias_vectors:
                pred=np.full(len(val),-1,dtype=int);local={int(row):j for j,row in enumerate(val)}
                for ids in val_groups.values():
                    loc=np.asarray([local[i] for i in ids]);k=int((base[loc]+np.asarray(bias)[None]).sum(0).argmax());pred[loc]=k
                hard=np.eye(4,dtype=np.float32)[pred]
                met=exp.score(hard,p[val],val,people,target,np.arange(len(frame)),points,centers)
                key=(met["sentinel_mean_distance_m"],-met["occupancy_exact"],met["count_mae"])
                ranked.append((key,name,alpha,bias,met))
    ranked.sort(key=lambda q:q[0]);_,selected_zone,selected_alpha,selected_bias,val_selected=ranked[0];zone_p=zone_models[selected_zone];evidence=count_zone_evidence(zone_p);bias=np.asarray(selected_bias)
    print(f"Validation selected location={selected_zone}, zone_evidence={selected_alpha:g}, count_bias={selected_bias}, distance={val_selected['sentinel_mean_distance_m']:.3f}m",flush=True)
    blind_routes={}
    for i in blind:blind_routes.setdefault(info[i]["route"],[]).append(i)
    for key in blind_routes:blind_routes[key].sort(key=lambda i:info[i]["order"])
    bad={k:len(v) for k,v in blind_routes.items() if len(v)!=10}
    if bad:raise ValueError(f"Blind route groups must contain 10 ordered waypoints: {bad}")
    # Scene-independent baseline: each waypoint chooses its own count and top-k zones.
    base_count=count_p.argmax(1);base_zone=np.asarray([occupancy(int(c),zone_p[i]) for i,c in enumerate(base_count)])
    calibrated_count=(np.log(np.clip(count_p,1e-6,1))+selected_alpha*evidence+bias[None]).argmax(1)
    calibrated_zone=np.asarray([occupancy(int(c),zone_p[i]) for i,c in enumerate(calibrated_count)])
    rows=[];route_counts={};fixed_count=np.full(len(frame),-1,dtype=int);route_truth_ok=True
    for key,ids in sorted(blind_routes.items()):
        q=np.sum(np.log(np.clip(count_p[ids],1e-6,1))+selected_alpha*evidence[ids]+bias[None],axis=0);k=int(q.argmax());route_counts[key]={"prediction":k,"route_score":q.tolist(),"waypoints":len(ids)}
        fixed_count[ids]=k;route_truth_ok &= bool(np.all(people[ids]==people[ids[0]]))
        independent=np.asarray([occupancy(k,zone_p[i]) for i in ids])
        tracked,states=viterbi(ids,zone_p,k,centers,PRIMARY_LAMBDA)
        for local,i in enumerate(ids):rows.append({"row":i,"route":key,"order":info[i]["order"],"true_count":int(people[i]),"route_count":k,"independent_zones":";".join(str(z+1) for z in np.flatnonzero(independent[local])),"tracked_zones":";".join(str(z+1) for z in np.flatnonzero(tracked[local])),"true_zones":";".join(str(z+1) for z in np.flatnonzero(target[i])),"true_xy":";".join(f"{x:.3f},{y:.3f}" for x,y in points[i,:int(people[i])]),"tracked_xy":";".join(f"{x:.3f},{y:.3f}" for x,y in coords_for(tracked[local],centers))})
    rows.sort(key=lambda x:x["row"])
    route_acc=np.mean([route_counts[key]["prediction"]==people[ids[0]] for key,ids in blind_routes.items()])
    out={"route_count_predictions":route_counts,"blind_route_count_labels_are_constant":route_truth_ok,"route_count_accuracy":float(route_acc),"continuity_penalty_log_units_per_meter":PRIMARY_LAMBDA}
    tracked_map={int(r["row"]):np.asarray([int(v)-1 for v in r["tracked_zones"].split(";") if v],dtype=int) for r in rows}
    indep_route_mask=np.asarray([occupancy(int(fixed_count[i]),zone_p[i]) for i in blind])
    tracked_mask=np.zeros((len(frame),9),dtype=bool)
    for i,zs in tracked_map.items():tracked_mask[i,zs]=True
    block_count=np.full(len(frame),-1,dtype=int);block_scores={}
    blind_blocks={}
    for i in blind:blind_blocks.setdefault(info[i]["block"],[]).append(i)
    for block,ids in blind_blocks.items():
        s=np.sum(np.log(np.clip(count_p[ids],1e-6,1))+selected_alpha*evidence[ids]+bias[None],axis=0);k=int(s.argmax());block_count[ids]=k
        block_scores[block]={"prediction":k,"score":s.tolist(),"waypoints":len(ids)}
    block_independent=np.asarray([occupancy(int(block_count[i]),zone_p[i]) for i in blind])
    block_tracked=np.zeros((len(frame),9),dtype=bool)
    for key,ids in sorted(blind_routes.items()):
        k=int(block_count[ids[0]]);z,_=viterbi(ids,zone_p,k,centers,PRIMARY_LAMBDA)
        for j,i in enumerate(ids):block_tracked[i]=z[j]
    out["scene_independent"]=metrics(blind,base_count[blind],base_zone[blind],people,points)
    out["scene_calibrated_joint"]=metrics(blind,calibrated_count[blind],calibrated_zone[blind],people,points)
    out["route_count_only"]=metrics(blind,fixed_count[blind],indep_route_mask,people,points)
    out["route_count_plus_continuity"]=metrics(blind,fixed_count[blind],tracked_mask[blind],people,points)
    out["block_count_only"]=metrics(blind,block_count[blind],block_independent,people,points)
    out["block_count_plus_route_continuity"]=metrics(blind,block_count[blind],block_tracked[blind],people,points)
    out["block_count_accuracy"]=float(np.mean([block_scores[k]["prediction"]==people[ids[0]] for k,ids in blind_blocks.items()]))
    out["block_count_predictions"]=block_scores
    out["validation_selection"]={"location_model":selected_zone,"zone_evidence_weight":selected_alpha,"count_logit_bias":list(selected_bias),"validation_metrics":val_selected,"conditional_location_top4":[{"model":q[2],"metrics":q[3]} for q in conditional[:4]],"candidates_tested":len(ranked),"top_candidates":[{"location_model":q[1],"zone_evidence_weight":q[2],"count_logit_bias":list(q[3]),"validation_distance_m":q[4]["sentinel_mean_distance_m"],"validation_exact_occupancy":q[4]["occupancy_exact"],"validation_count_accuracy":q[4]["count_accuracy"]} for q in ranked[:20]]}
    out["method"]="Validation-selected Mantis count calibration and location probabilities. For each known 10-waypoint route, sum count plus cardinality-constrained zone evidence and hold the route count fixed. Decode waypoint locations independently or with a minimum-matched movement penalty. Blind labels are used only for final evaluation."
    out["device"]="CPU post-processing";out["elapsed_seconds"]=time.perf_counter()-started;out["route_count_predictions"]=route_counts
    REPORT.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");pd.DataFrame(rows).drop(columns=["row"]).to_csv(PREDICTIONS,index=False,encoding="utf-8-sig")
    print(json.dumps({k:v for k,v in out.items() if k in ("scene_independent","route_count_only","route_count_plus_continuity","block_count_only","block_count_plus_route_continuity","block_count_accuracy","block_count_predictions","route_count_accuracy","blind_route_count_labels_are_constant","route_count_predictions","elapsed_seconds")},ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__":main()
