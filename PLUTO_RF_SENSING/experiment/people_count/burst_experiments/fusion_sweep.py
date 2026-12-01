"""Validation-only probability fusion of the existing pipeline and new pooled CSI net."""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_experiments as exp
from scene_pool_sweep import pool_scenes
from advanced_sweep import make_model
PRE=HERE.parents[1]/"preprocessing"/"06_burst_utilization"
OUT=HERE/"fusion_sweep.json"

def main():
    torch.set_num_threads(min(8,torch.get_num_threads()))
    z=np.load(PRE/"all_burst_csi.npz",allow_pickle=False)
    frame=pd.DataFrame(json.loads(str(z["metadata"].item())))
    valid=np.flatnonzero((z["offsets"][1:]-z["offsets"][:-1])>0)
    frame=frame.iloc[valid].reset_index(drop=True)
    target,points,zpoints=exp.labels(frame)
    y=frame.people_count.to_numpy(int);split=frame.split.to_numpy(str);n=len(frame);scene_rows=np.arange(n)
    centers=exp.zone_coordinates(zpoints,split=="train")
    # Existing selected count head probabilities, joined by immutable record_id.
    count=pd.read_csv(HERE.parents[0]/"deep_learning"/"predictions.csv")
    count=count[count.model.eq("Mantis_2026")].set_index("record_id")
    base_count=np.stack([count.loc[int(r.record_id),["p_0","p_1","p_2","p_3"]].to_numpy(float) for r in frame.itertuples()]).astype(np.float32)
    # Existing selected location head, joined by record key.
    loc=np.load(PRE/"deep_location_probabilities.npz",allow_pickle=True)
    loc_idx={str(k):i for i,k in enumerate(loc["record_key"].astype(str))}
    base_zone=np.stack([loc["TCN"][loc_idx[str(k)]] for k in frame.record_key]).astype(np.float32)
    # Best new full-scene model selected on Validation only.
    bundle=torch.load(HERE/"scene_pool_best.pt",map_location="cpu",weights_only=False)
    csi=z["csi"];offsets=z["offsets"]
    all_x,_,_=pool_scenes(csi,offsets,z["iq_index"],pd.DataFrame(json.loads(str(z["metadata"].item()))),bundle["pool"])
    x=all_x[valid]
    model=make_model(bundle["model_name"],x.shape[2]);model.load_state_dict(bundle["state"]);model.eval()
    pcount=[];pzone=[]
    with torch.inference_mode():
        for st in range(0,n,16):
            a,b=model(torch.from_numpy(x[st:st+16]));pcount.append(a.softmax(1).numpy());pzone.append(b.sigmoid().numpy())
    new_count=np.concatenate(pcount);new_zone=np.concatenate(pzone)
    val=np.flatnonzero(split=="val");test=np.flatnonzero(split=="test");blind=np.flatnonzero(split=="blind")
    def metric(a,b,ids): return exp.score(a[ids],b[ids],ids,y,target,scene_rows,points,centers)
    def key(m):return (-m["sentinel_mean_distance_m"],m["occupancy_exact"],m["zone_macro_f1"],-m["count_mae"])
    candidates=[]
    for wc in np.linspace(0,1,11):
        pc=(1-wc)*base_count+wc*new_count
        for wz in np.linspace(0,1,11):
            pz=(1-wz)*base_zone+wz*new_zone
            m=metric(pc,pz,val)
            candidates.append((key(m),float(wc),float(wz),m))
    _,wc,wz,val_metric=max(candidates,key=lambda r:r[0])
    pc=(1-wc)*base_count+wc*new_count;pz=(1-wz)*base_zone+wz*new_zone
    parts={part:metric(pc,pz,ids) for part,ids in (("val",val),("test",test),("blind",blind))}
    baseline={part:metric(base_count,base_zone,ids) for part,ids in (("val",val),("test",test),("blind",blind))}
    report={"status":"complete","selection":"Grid search on Validation only; minimum sentinel mean distance, then exact occupancy, zone macro-F1, count MAE","count_weight_new_model":wc,"zone_weight_new_model":wz,"best_validation":val_metric,"metrics":parts,"baseline_recomputed":baseline,"grid_size":121,"note":"No GUI/default checkpoint changed."}
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
