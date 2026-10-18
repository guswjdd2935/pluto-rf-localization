
from pathlib import Path
import csv, json, re
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Works over Remote SSH, files saved instead of GUI windows
import matplotlib.pyplot as plt
from scipy.signal import welch
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

# ================== EDIT HERE; NO COMMAND-LINE ARGUMENTS ==================
DATA_ROOT = Path('/workspace/pluto_sdr/data/TX-30,RX71')
OUTPUT_DIR = Path('/workspace/pluto_sdr/result/location_regression')
GRID_STEP_METERS = None  # e.g. 0.35 ONLY if x01 is 35 cm from x00 and y01 likewise
N_PER_SEG = 1024
PSD_BINS = 128
TEST_FRACTION = 0.25
RANDOM_SEED = 42
FOREST_TREES = 150
# ========================================================================
COORD_PATTERN = re.compile(r'^x(\d+)_y(\d+)$', re.IGNORECASE)


def extract_features(path):
    a = np.load(path, allow_pickle=False)
    if np.iscomplexobj(a):
        x = a.reshape(-1)
    elif a.ndim == 2 and a.shape[1] == 2:
        x = a[:, 0] + 1j*a[:, 1]
    else:
        raise ValueError(f'IQ is not complex: shape={a.shape}, dtype={a.dtype}')
    if x.size < max(2048, N_PER_SEG) or not np.all(np.isfinite(x)):
        raise ValueError('short or nonfinite IQ')
    x = np.asarray(x, np.complex64)
    x = x - np.mean(x)
    rms = float(np.sqrt(np.mean(np.abs(x)**2)))
    if not np.isfinite(rms) or rms < 1e-10:
        raise ValueError('zero or invalid RMS')
    _, power = welch(x, fs=1., nperseg=N_PER_SEG, noverlap=N_PER_SEG//2,
                     return_onesided=False, scaling='density')
    power = np.fft.fftshift(power.real)
    edges = np.linspace(0, len(power), PSD_BINS+1, dtype=int)
    pooled = np.array([power[edges[i]:edges[i+1]].mean() for i in range(PSD_BINS)])
    return np.r_[10*np.log10(np.maximum(pooled, 1e-20)), 20*np.log10(rms)].astype('float32')


def discover_files(root):
    """Only folders EXACTLY matching xNN_yNN count as labeled coordinates."""
    rows = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        m = COORD_PATTERN.fullmatch(folder.name)
        if not m:
            continue
        xy = (int(m.group(1)), int(m.group(2)))
        for path in sorted(folder.rglob('iq_*.npy')):
            # session: immediate child folder if present; otherwise coordinate folder itself
            rel = path.relative_to(folder)
            session = f'{folder.name}/{rel.parts[0]}' if len(rel.parts)>1 else folder.name
            rows.append((path, xy, session))
    return rows


def main():
    if not DATA_ROOT.is_dir():
        raise RuntimeError(f'Data directory missing: {DATA_ROOT}')
    if GRID_STEP_METERS is not None and GRID_STEP_METERS <= 0:
        raise ValueError('GRID_STEP_METERS must be > 0 or None')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_rows = discover_files(DATA_ROOT)
    if not raw_rows:
        raise RuntimeError('No iq_*.npy under xNN_yNN folders. Check DATA_ROOT / folder names.')
    print('Coordinate folders detected:', len(set(r[1] for r in raw_rows)))
    print('IQ files discovered:', len(raw_rows))
    X, y, groups, paths, rejected = [], [], [], [], []
    scale = GRID_STEP_METERS if GRID_STEP_METERS is not None else 1.0
    unit = 'm' if GRID_STEP_METERS is not None else 'grid units'
    for path, xy, session in raw_rows:
        try:
            f = extract_features(path)
        except Exception as exc:
            rejected.append((str(path), str(exc)))
            continue
        X.append(f)
        y.append([xy[0]*scale, xy[1]*scale])
        groups.append(session)
        paths.append(str(path))
    (OUTPUT_DIR/'rejected_files.txt').write_text('\n'.join(f'{p}\t{reason}' for p,reason in rejected),encoding='utf-8')
    if len(X)<8:
        raise RuntimeError(f'Not enough valid IQ files: {len(X)}')
    X, y, groups = np.asarray(X), np.asarray(y,float), np.asarray(groups)
    distinct_positions = np.unique(y, axis=0)
    if len(distinct_positions)<2:
        raise RuntimeError('At least two distinct xNN_yNN positions are required.')
    if len(np.unique(groups))<2:
        raise RuntimeError('Need at least two separate recording sessions or coordinate folders.')

    # Hold out complete sessions. Seek a test set with positions also present in train,
    # so the evaluation reflects location prediction rather than forced extrapolation.
    splitter = GroupShuffleSplit(n_splits=150, test_size=TEST_FRACTION, random_state=RANDOM_SEED)
    preferred, fallback = None, None
    for tr, te in splitter.split(X, y, groups):
        if len(np.unique(y[tr],axis=0))<2: continue
        if fallback is None: fallback=(tr,te)
        train_pos = set(map(tuple,y[tr])); test_pos = set(map(tuple,y[te]))
        if test_pos.issubset(train_pos):
            preferred=(tr,te);break
    if preferred is not None:
        tr,te=preferred; test_mode='session_disjoint_seen_coordinates'
    elif fallback is not None:
        tr,te=fallback; test_mode='session_disjoint_unseen_coordinates_possible'
        print('WARNING: Some test positions are absent from training. Results include coordinate generalization/extrapolation.')
    else:
        raise RuntimeError('Not enough train coordinate diversity for a valid session split.')
    print(f'Valid={len(X)}, rejected={len(rejected)}, train={len(tr)}, test={len(te)}')
    print('Split:',test_mode,'| units:',unit)
    print('Train positions:',len(np.unique(y[tr],axis=0)),'Test positions:',len(np.unique(y[te],axis=0)))

    models = {
        'mean_baseline': DummyRegressor(strategy='mean'),
        'ridge': make_pipeline(StandardScaler(), Ridge(alpha=10.)),
        'random_forest': RandomForestRegressor(n_estimators=FOREST_TREES, min_samples_leaf=3,
                                               max_features=.8, n_jobs=-1,random_state=RANDOM_SEED)
    }
    metrics, preds = {}, {}
    for name, model in models.items():
        model.fit(X[tr], y[tr])
        p = model.predict(X[te]); preds[name]=p
        d = np.linalg.norm(y[te]-p,axis=1)
        metrics[name]={'distance_mae':float(d.mean()), 'distance_rmse':float(np.sqrt(np.mean(d*d))),
                       'p50':float(np.percentile(d,50)), 'p90':float(np.percentile(d,90))}
        joblib.dump(model, OUTPUT_DIR/f'{name}.joblib')
        print(f'{name:14s} distance MAE={d.mean():.4f} {unit}, RMSE={np.sqrt(np.mean(d*d)):.4f} {unit}, P90={np.percentile(d,90):.4f} {unit}')
    best=min(('ridge','random_forest'),key=lambda k:metrics[k]['distance_mae'])
    pred=preds[best]; err=np.linalg.norm(pred-y[te],axis=1)
    fig,ax=plt.subplots(figsize=(7,6))
    ax.scatter(y[te,0],y[te,1],s=25,alpha=.6,label='Ground truth')
    ax.scatter(pred[:,0],pred[:,1],s=20,alpha=.6,label='Prediction')
    for i in range(min(120,len(te))):
        ax.plot([y[te[i],0],pred[i,0]],[y[te[i],1],pred[i,1]],alpha=.15,color='gray',lw=.8)
    ax.set(xlabel=f'X ({unit})',ylabel=f'Y ({unit})',title=f'GT vs prediction: {best}')
    ax.set_aspect('equal',adjustable='datalim');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUTPUT_DIR/'01_gt_vs_pred.png',dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,4))
    for name,p in preds.items():
        e=np.sort(np.linalg.norm(y[te]-p,axis=1))
        ax.plot(e,np.arange(1,len(e)+1)/len(e),label=name)
    ax.set(xlabel=f'Position error ({unit})',ylabel='CDF',title='Position error CDF')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUTPUT_DIR/'02_error_cdf.png',dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,5))
    scatter=ax.scatter(y[te,0],y[te,1],c=err,s=30,cmap='viridis')
    fig.colorbar(scatter,ax=ax,label=f'Error ({unit})')
    ax.set(xlabel=f'GT X ({unit})',ylabel=f'GT Y ({unit})',title='Error by location')
    ax.set_aspect('equal',adjustable='datalim');fig.tight_layout()
    fig.savefig(OUTPUT_DIR/'03_error_locations.png',dpi=160);plt.close(fig)

    with (OUTPUT_DIR/'test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['path','session',f'gt_x_{unit}',f'gt_y_{unit}',f'pred_x_{unit}',f'pred_y_{unit}',f'error_{unit}'])
        for i,p,d in zip(te,pred,err):
            w.writerow([paths[i],groups[i],*y[i],*p,float(d)])
    details={
        'coordinate_rule':'xNN_yNN parsed as grid indices',
        'grid_step_meters':GRID_STEP_METERS,
        'unit':unit,'split':test_mode,
        'total_valid':len(X),'rejected':len(rejected),'train_files':len(tr),'test_files':len(te),
        'train_sessions':len(set(groups[tr])),'test_sessions':len(set(groups[te])),
        'n_train_positions':len(np.unique(y[tr],axis=0)),
        'n_test_positions':len(np.unique(y[te],axis=0)),
        'best_model_selected_on_test_exploratory_only':best,
        'models':metrics,
        'limitations':'No holdout validation for model selection. Folders may encode grid indices, not meters. Session-disjoint does not guarantee independent dates or hardware conditions.'
    }
    (OUTPUT_DIR/'summary.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nSaved results to:', OUTPUT_DIR)
    print('Best exploratory model:',best)

if __name__=='__main__':
    main()
