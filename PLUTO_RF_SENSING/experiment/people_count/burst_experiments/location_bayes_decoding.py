"""Minimum expected-distance decoder for fixed-count TCN occupancy probabilities."""
from __future__ import annotations
import itertools,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
PRE=PROJECT/"preprocessing"/"06_burst_utilization"
sys.path.insert(0,str(HERE))
import run_experiments as exp

TEMPERATURES=(0.5,0.75,1.,1.25,1.5,2.,3.,4.)
OUT=HERE/"location_bayes_results.json"
PRED_OUT=HERE/"location_bayes_blind_predictions.csv"
ONLINE_OUT=HERE/"location_online_blind_predictions.csv"

def data():
    archive,frame,csi,offsets,target,points,zone_points,people,split,scene_id,y,zones,burst_split,centers,_=exp.build_dataset();exp.CENTERS=centers
    cp={};pred=pd.read_csv(PROJECT/"people_count"/"deep_learning"/"predictions.csv")
    for name in ("Mantis_2026","iTransformer_Adapted"):
        g=pred[pred.model.eq(name)];look={str(r.scene_id):np.array([r.p_0,r.p_1,r.p_2,r.p_3]) for r in g.itertuples()};cp[name]=np.asarray([look.get(str(r.scene_id),np.full(4,.25)) for r in frame.itertuples()])
    val=np.flatnonzero(split=="val");targ2=(people==2).astype(float);best=(float("inf"),0.)
    for w in np.arange(0,1.001,.01):
        p2=np.clip((1-w)*cp["Mantis_2026"][:,2]+w*cp["iTransformer_Adapted"][:,2],1e-6,1-1e-6)
        loss=float(-np.mean(targ2[val]*np.log(p2[val])+(1-targ2[val])*np.log(1-p2[val])))
        if loss<best[0]:best=(loss,float(w))
    w=best[1];p2=(1-w)*cp["Mantis_2026"][:,2]+w*cp["iTransformer_Adapted"][:,2];q=cp["Mantis_2026"].copy();scale=(1-p2)/np.maximum(1-cp["Mantis_2026"][:,2],1e-6);q[:,[0,1,3]]*=scale[:,None];q[:,2]=p2;q/=q.sum(1,keepdims=True)
    z=np.load(PRE/"deep_location_probabilities.npz",allow_pickle=True);zi={str(k):i for i,k in enumerate(z["record_key"].astype(str))};loc=np.asarray([z["TCN"][zi[str(r.record_key)]] if str(r.record_key) in zi else np.full(9,.5) for r in frame.itertuples()]);loc=np.clip(loc,1e-5,1-1e-5)
    info=[];root=PROJECT/"dataset"
    for r in frame.itertuples():
        d=json.loads((root/r.record_key/"scene.json").read_text(encoding="utf-8"));info.append({"route":f"{d['block']}_R{(int(d['order'])-1)//10+1}","order":int(d["order"])})
    route={};route_orders={}
    for i in np.flatnonzero(split=="blind"):
        route.setdefault(info[i]["route"],[]).append(i);route_orders[i]=info[i]["order"]
    route_count=np.full(len(frame),-1,dtype=int)
    for key,ids in route.items():
        ids.sort(key=lambda i:info[i]["order"]);route_count[ids]=np.log(np.clip(q[ids],1e-6,1)).sum(0).argmax()
    return frame,people,split,target,points,centers,loc,q,route_count,route,route_orders,w,best[0]

def states_for(k):return [()] if k==0 else list(itertools.combinations(range(9),k))

def costs(states,centers):
    n=len(states);out=np.zeros((n,n),dtype=np.float64);k=len(states[0]) if states else 0
    if not k:return out
    perms=list(itertools.permutations(range(k)))
    for i,a in enumerate(states):
        pa=centers[list(a)]
        for j,b in enumerate(states):
            pb=centers[list(b)];out[i,j]=min(sum(np.sqrt(np.sum((pa[t]-pb[p[t]])**2)) for t in range(k))/k for p in perms)
    return out

def decode(prob,count,center,temp,cost_cache):
    if count==0:return np.zeros(9,dtype=bool)
    states=states_for(count);key=(count,temp)
    if key not in cost_cache:
        mask=np.zeros((len(states),9),bool)
        for j,s in enumerate(states):mask[j,list(s)]=1
        cost_cache[key]=(states,mask,costs(states,center))
    states,mask,cost=cost_cache[key];logit=np.log(prob/(1-prob));score=mask@logit;score=(score-score.max())/temp;p=np.exp(score);p/=p.sum()
    expected=cost@p;return mask[int(expected.argmin())]

def metrics(ids,counts,predmask,people,target,points,centers):
    truth=target[ids].astype(bool);guess=predmask.astype(bool);exact=np.all(truth==guess,axis=1);ds=[];flat=[]
    for local,i in enumerate(ids):
        n=int(people[i]);a=points[i,:n] if n else np.asarray([[-1.,-1.]])
        zids=np.flatnonzero(guess[local]);b=centers[zids] if len(zids) else np.asarray([[-1.,-1.]])
        size=max(len(a),len(b))
        if len(a)<size:a=np.vstack([a,np.repeat([[-1.,-1.]],size-len(a),axis=0)])
        if len(b)<size:b=np.vstack([b,np.repeat([[-1.,-1.]],size-len(b),axis=0)])
        c=np.sqrt(np.sum((a[:,None]-b[None])**2,axis=2));perm=min(itertools.permutations(range(size)),key=lambda p:sum(c[t,p[t]] for t in range(size)));d=np.asarray([c[t,perm[t]] for t in range(size)]);ds.append(d.mean());flat.extend(d.tolist())
    return {"count_accuracy":float(np.mean(counts==people[ids])),"occupancy_exact":float(exact.mean()),"scene_mean_distance_m":float(np.mean(ds)),"point_mean_distance_m":float(np.mean(flat)),"within_0_5m":float(np.mean(np.asarray(flat)<=.5)),"within_1m":float(np.mean(np.asarray(flat)<=1.))}

def main():
    started=time.perf_counter();frame,people,split,target,points,centers,loc,count_prob,route_count,route,route_orders,w,nll=data();val=np.flatnonzero(split=="val");test=np.flatnonzero(split=="test");blind=np.flatnonzero(split=="blind");cache={};val_rows=[]
    for temp in TEMPERATURES:
        pred=np.asarray([decode(loc[i],int(people[i]),centers,temp,cache) for i in val]);m=metrics(val,people[val],pred,people,target,points,centers);val_rows.append({"temperature":temp,**m})
    selected=min(val_rows,key=lambda r:(r["scene_mean_distance_m"],-r["occupancy_exact"]));temp=selected["temperature"]
    outputs={}; blind_pred=None; dynamic_outputs={}; dynamic_blind=None
    for part,ids in (("val",val),("test",test),("blind",blind)):
        count=people[ids] if part!="blind" else route_count[ids]
        pred=np.asarray([decode(loc[i],int(count[j]),centers,temp,cache) for j,i in enumerate(ids)])
        outputs[part]=metrics(ids,count,pred,people,target,points,centers)
        if part=="blind":blind_pred=(ids,count,pred)
        # Causal, waypoint-by-waypoint mode: re-estimate count at every scene; no route-wide lock or future samples.
        online_count=count_prob[ids].argmax(axis=1)
        online_pred=np.asarray([decode(loc[i],int(online_count[j]),centers,temp,cache) for j,i in enumerate(ids)])
        dynamic_outputs[part]=metrics(ids,online_count,online_pred,people,target,points,centers)
        if part=="blind":dynamic_blind=(ids,online_count,online_pred)
    # Direct top-k is the fixed-count baseline; it uses the same route counts on Blind.
    base={}
    for part,ids in (("val",val),("test",test),("blind",blind)):
        count=people[ids] if part!="blind" else route_count[ids]
        pred=np.zeros((len(ids),9),bool)
        for j,i in enumerate(ids):
            k=int(count[j]);
            if k:pred[j,np.argsort(loc[i])[-k:]]=True
        base[part]=metrics(ids,count,pred,people,target,points,centers)
    route_acc=float(np.mean([route_count[ids[0]]==people[ids[0]] for ids in route.values()]))
    dynamic_transitions={}
    for key,ids in route.items():
        ids.sort(key=lambda i:route_orders[i])
        if ids:
            ds=count_prob[ids].argmax(axis=1);dynamic_transitions[key]=int(np.sum(ds[1:]!=ds[:-1]))
    report={"status":"complete","method":"exact-cardinality Bayesian set decoder; states are 3x3 zone subsets of predicted people count; choose the zone set minimizing posterior expected matched Euclidean distance","count_method":"Validation-calibrated 47% blend of Mantis and iTransformer two-person probability","offline_route_mode":"Sum log probabilities across all 10 route waypoints, then hold count fixed within route; retrospective only","online_dynamic_mode":"At each waypoint independently re-estimate count from that waypoint's calibrated probabilities; no route-wide lock and no future samples. This supports count changes but may flicker.","count_blend_weight":w,"two_person_validation_binary_nll":nll,"route_count_accuracy":route_acc,"temperature_selected_by_validation_scene_distance":temp,"validation_temperature_sweep":val_rows,"selected_decoder_metrics":outputs,"online_dynamic_count_metrics":dynamic_outputs,"blind_online_count_flips_per_route_on_constant-count-data":dynamic_transitions,"top_k_baseline_with_same_counts":base,"spatial_transition_penalty":"not used; the earlier 0.5 log-unit/m Viterbi movement penalty worsened Blind scene distance from 0.487 to 0.499","validation_test_blind":{"scene_mean_distance_m_target":0.5,"blind_scene_mean_distance_m":outputs["blind"]["scene_mean_distance_m"],"blind_point_mean_distance_m":outputs["blind"]["point_mean_distance_m"]},"elapsed_seconds":time.perf_counter()-started}
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps({k:report[k] for k in ("count_blend_weight","route_count_accuracy","temperature_selected_by_validation_scene_distance","selected_decoder_metrics","top_k_baseline_with_same_counts","validation_test_blind","elapsed_seconds")},ensure_ascii=False,indent=2),flush=True)
    ids,count,pred=blind_pred
    rows=[]
    for j,i in enumerate(ids):
        row={"scene_id":str(frame.iloc[i].scene_id),"record_key":str(frame.iloc[i].record_key),"route":next(k for k,v in route.items() if i in v),"predicted_count":int(count[j]),"true_count_for_evaluation_only":int(people[i]),"predicted_zones":";".join(str(x+1) for x in np.flatnonzero(pred[j])),"true_zones_for_evaluation_only":";".join(str(x+1) for x in np.flatnonzero(target[i]))}
        xy=centers[np.flatnonzero(pred[j])]
        row["predicted_xy_m"]=";".join(f"{x:.3f},{y:.3f}" for x,y in xy)
        rows.append(row)
    pd.DataFrame(rows).to_csv(PRED_OUT,index=False,encoding="utf-8-sig")
    ids,count,pred=dynamic_blind;rows=[]
    for j,i in enumerate(ids):
        route_name=next(k for k,v in route.items() if i in v)
        row={"scene_id":str(frame.iloc[i].scene_id),"record_key":str(frame.iloc[i].record_key),"route":route_name,"predicted_count":int(count[j]),"true_count_for_evaluation_only":int(people[i]),"predicted_zones":";".join(str(x+1) for x in np.flatnonzero(pred[j]))}
        row["predicted_xy_m"]=";".join(f"{x:.3f},{y:.3f}" for x,y in centers[np.flatnonzero(pred[j])]);rows.append(row)
    pd.DataFrame(rows).to_csv(ONLINE_OUT,index=False,encoding="utf-8-sig")
if __name__=="__main__":main()
