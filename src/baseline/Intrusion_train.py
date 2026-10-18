#!/usr/bin/env python3
"""Binary intrusion baseline: received IQ -> Welch log-PSD -> Logistic Regression.
No frame synchronization or TX reference is required.
"""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', default='/workspace/pluto_sdr/data/TX-30,RX71')
    p.add_argument('--output', default='/workspace/pluto_sdr/result/intrusion_baseline')
    p.add_argument('--positive-folders', nargs='*', default=None,
                   help='Explicit occupied class directory names (e.g. 1 people1). Default: every class folder except empty; print detected classes.')
    p.add_argument('--nperseg', type=int, default=1024)
    p.add_argument('--bins', type=int, default=128)
    p.add_argument('--test-size', type=float, default=0.25)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--allow-file-split', action='store_true',
                   help='Exploratory ONLY: split files when session split is impossible (likely data leakage).')
    p.add_argument('--ignore-removal-csv', action='store_true',
                   help='Include removal candidates (not recommended).')
    return p.parse_args()


def load_iq(path):
    a = np.load(path, allow_pickle=False)
    if np.iscomplexobj(a):
        x = a.ravel()
    elif a.ndim == 2 and a.shape[-1] == 2:
        x = a[..., 0].ravel() + 1j * a[..., 1].ravel()
    else:
        raise ValueError(f'Not IQ complex or [N,2]: {a.shape}, {a.dtype}')
    if x.size < 2048 or not np.all(np.isfinite(x)):
        raise ValueError('Too short, NaN or Inf')
    return np.asarray(x, dtype=np.complex64)


def feature(path, nperseg, bins):
    x = load_iq(path)
    # DC offset removal; no per-file RMS normalization, retains power information.
    x = x - np.mean(x)
    rms = float(np.sqrt(np.mean(np.abs(x)**2)))
    if not np.isfinite(rms) or rms <= 1e-10:
        raise ValueError('Zero / invalid RMS')
    # scipy Welch works for complex-valued IQ; two-sided PSD.
    f, psd = welch(x, fs=1.0, nperseg=nperseg, noverlap=nperseg//2,
                   return_onesided=False, scaling='density')
    f = np.fft.fftshift(f)
    psd = np.fft.fftshift(psd.real)
    # No changing input size among samples: pool adjacent FFT bins in fixed bands.
    if bins > len(psd):
        raise ValueError('--bins must be <= --nperseg')
    edges = np.linspace(0, len(psd), bins+1, dtype=int)
    pooled = np.array([np.mean(psd[edges[i]:edges[i+1]]) for i in range(bins)])
    logpsd = 10 * np.log10(np.maximum(pooled, 1e-20))
    # Include absolute signal level; this may be confounded by unstable TX/RX gains.
    feat = np.concatenate([logpsd, [20*np.log10(rms)]]).astype(np.float32)
    return feat, logpsd, rms


@lru_cache(maxsize=32)
def cached_candidates(class_dir):
    result = []
    for csv_path in class_dir.rglob("removal_candidates.csv"):
        try:
            with csv_path.open(encoding="utf-8-sig", newline="") as fh:
                result.extend((csv_path, [str(v).strip().replace("\\", "/") for v in row if str(v).strip()]) for row in csv.reader(fh))
        except (OSError, UnicodeError, csv.Error) as e:
            print(f"[WARN] Could not read removal CSV: {csv_path}: {e}")
    return result

def excluded_by_csv(path, class_dir):
    """Match CSV entries only within their class, favouring full path or session/file pair.
    Ambiguous basename-only entries in a class-wide CSV are ignored for safety.
    """
    for csv_path, strings in cached_candidates(class_dir):
        joined = ' '.join(strings)
        full = path.as_posix()
        rel = path.relative_to(class_dir).as_posix()
        if full in joined or rel in joined:
            return True
        if csv_path.parent == path.parent and path.name in joined:
            return True
        if path.parent.name in joined and path.name in joined:
            return True
    return False


def main():
    a = parse_args()
    root, out = Path(a.data_root), Path(a.output)
    if not root.is_dir():
        raise SystemExit(f'Missing data folder: {root}')
    out.mkdir(parents=True, exist_ok=True)
    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    empties = [d for d in class_dirs if d.name.lower() in ('empty', '0', 'zero', 'none', 'no_people')]
    if len(empties) != 1:
        raise SystemExit(f'Expected exactly one empty class folder. Found: {[d.name for d in class_dirs]}')
    empty = empties[0]
    if a.positive_folders is not None:
        positives = [root / n for n in a.positive_folders]
        missing = [str(d) for d in positives if not d.is_dir()]
        if missing:
            raise SystemExit(f'Occupied folders not found: {missing}')
        positives = [d for d in positives if d != empty]
    else:
        positives = [d for d in class_dirs if d != empty and any(d.rglob('iq_*.npy'))]
    if not positives:
        raise SystemExit('No occupied samples found. Use --positive-folders folder_name.')
    print('Empty class:', empty.name)
    print('Occupied class folders:', [d.name for d in positives])
    paths, labels, groups, features, profiles, rms_values = [], [], [], [], [], []
    rejected, excluded = [], []
    for label, dirs in ((0, [empty]), (1, positives)):
        for folder in dirs:
            files = sorted(folder.rglob('iq_*.npy'))
            print(f'[{folder.name}] iq files found: {len(files)}')
            for i, path in enumerate(files, 1):
                if not a.ignore_removal_csv and excluded_by_csv(path, folder):
                    excluded.append(str(path)); continue
                try:
                    fv, psd, rms = feature(path, a.nperseg, a.bins)
                except Exception as exc:
                    rejected.append((str(path), str(exc))); continue
                paths.append(str(path)); labels.append(label)
                # Group all captures from the same timestamp directory; never split within one group.
                session = path.parent.relative_to(folder).as_posix()
                groups.append(f'{folder.name}/{session}')
                features.append(fv); profiles.append(psd); rms_values.append(rms)
                if i % 250 == 0:
                    print(f'  processed {i}/{len(files)} files')
    if not features:
        raise SystemExit('No valid IQ files')
    X = np.stack(features)
    y = np.array(labels, dtype=np.int64)
    groups = np.array(groups)
    print('Valid:', len(y), 'empty:', np.sum(y == 0), 'occupied:', np.sum(y == 1))
    print('Sessions:', len(set(groups)), 'per class:',
          {cl: len(set(groups[y == cl])) for cl in (0, 1)})
    if len(set(y)) != 2 or min(np.bincount(y)) < 2:
        raise SystemExit('Need at least two files in each class.')

    split_mode = 'session_disjoint'
    train_i = test_i = None
    if all(len(set(groups[y == cl])) >= 2 for cl in (0, 1)):
        # Seek a split that contains both classes in train and test.
        gss = GroupShuffleSplit(n_splits=150, test_size=a.test_size, random_state=a.seed)
        for tr, te in gss.split(X, y, groups):
            if len(set(y[tr])) == 2 and len(set(y[te])) == 2:
                train_i, test_i = tr, te
                break
    if train_i is None:
        if not a.allow_file_split:
            raise SystemExit('Cannot make group-disjoint train/test split with both classes. '
                             'Collect >=2 distinct recording sessions PER class and retry, '
                             'or use --allow-file-split for an exploratory, leakage-prone result.')
        print('\n[WARNING] FILE-LEVEL SPLIT: SAME RECORDING SESSION MAY APPEAR IN TRAIN AND TEST.')
        print('[WARNING] Accuracy is exploratory, NOT evidence of generalization.\n')
        split_mode = 'file_level_LEAKAGE_RISK'
        train_i, test_i = train_test_split(np.arange(len(y)), test_size=a.test_size,
                                         stratify=y, random_state=a.seed)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,
                              class_weight='balanced', random_state=a.seed))
    model.fit(X[train_i], y[train_i])
    pred = model.predict(X[test_i]); prob = model.predict_proba(X[test_i])[:, 1]
    cm = confusion_matrix(y[test_i], pred, labels=[0, 1])
    report = classification_report(y[test_i], pred, labels=[0, 1],
                                   target_names=['empty','occupied'],
                                   digits=4, zero_division=0)
    acc = accuracy_score(y[test_i], pred)
    bacc = balanced_accuracy_score(y[test_i], pred)
    auc = roc_auc_score(y[test_i], prob)
    print('\nSplit:', split_mode, 'Train:', len(train_i), 'Test:', len(test_i))
    print(f'Accuracy={acc:.4f} Balanced accuracy={bacc:.4f} ROC AUC={auc:.4f}')
    print(report)
    with (out/'classification_report.txt').open('w', encoding='utf-8') as f:
        f.write(f'Split: {split_mode}\nTrain: {len(train_i)}, Test: {len(test_i)}\n')
        f.write(f'Accuracy: {acc:.4f}, Balanced accuracy: {bacc:.4f}, ROC AUC: {auc:.4f}\n\n'+report)
    fig, ax = plt.subplots(figsize=(5.5,4.7))
    ConfusionMatrixDisplay(cm, display_labels=['empty','occupied']).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title('Intrusion detection - test confusion matrix')
    fig.tight_layout(); fig.savefig(out/'01_confusion_matrix.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    hz = np.linspace(-0.5, 0.5, a.bins, endpoint=False)
    for cl, name in [(0,'empty'),(1,'occupied')]:
        psdmat = np.asarray(profiles)[train_i][y[train_i] == cl]
        ax.plot(hz, np.median(psdmat, axis=0), label=f'{name} (train median)')
    ax.set(xlabel='Normalized frequency (cycles/sample)', ylabel='Welch PSD (dB)',
           title='Training-set class median spectrum')
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(out/'02_class_psd.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,4))
    fpr,tpr,_ = roc_curve(y[test_i],prob)
    ax.plot(fpr,tpr,label=f'AUC={auc:.3f}')
    ax.plot([0,1],[0,1],'--',alpha=.5)
    ax.set(xlabel='False positive rate', ylabel='True positive rate', title='ROC (test)')
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(out/'03_roc.png',dpi=160); plt.close(fig)
    with (out/'test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['path','true_label','pred_label','prob_occupied','session'])
        for j,pr,pp in zip(test_i,pred,prob):
            wr.writerow([paths[j],int(y[j]),int(pr),float(pp),groups[j]])
    info=dict(data_root=str(root),positive_folders=[d.name for d in positives],
              samples=len(y),n_empty=int(sum(y==0)),n_occupied=int(sum(y==1)),
              sessions={cl:len(set(groups[y==idx])) for idx,cl in enumerate(['empty','occupied'])},
              split_mode=split_mode,train_size=len(train_i),test_size=len(test_i),
              accuracy=float(acc),balanced_accuracy=float(bacc),roc_auc=float(auc),
              confusion_matrix=cm.tolist(),n_excluded=len(excluded),n_rejected=len(rejected),
              nperseg=a.nperseg,bins=a.bins,seed=a.seed)
    (out/'summary.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'excluded_files.txt').write_text('\n'.join(excluded),encoding='utf-8')
    (out/'rejected_files.txt').write_text('\n'.join(f'{p}\t{msg}' for p,msg in rejected),encoding='utf-8')
    import joblib
    joblib.dump(model, out/'intrusion_model.joblib')
    print('\nSaved to:',out)
    print('Confusion matrix rows=true, columns=predicted:')
    print(cm)

if __name__ == '__main__':
    main()
