"""Shared loader + evaluation helpers for the Optimization-project team (data version v2).
Usage (any notebook):
    import sys; sys.path.append('OptProject/src')
    import common
    sc = common.get_scenario('S2_px')                       # all 128 features
    sc = common.get_scenario('S2_px', feature_idx=common.load_selected_features())   # after Member 3 saved the GA mask
    summary, per_class = common.evaluate_predictions(sc['y_test'], model.predict(sc['X_test']), sc['rare_class'])
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

CLASS_NAMES = ['Ethanol', 'Ethylene', 'Ammonia', 'Acetaldehyde', 'Acetone', 'Toluene']
SPLIT_CODES = {0: 'train', 1: 'val', 2: 'hist_test', 3: 'adapt', 4: 'test'}


def _root(project_dir=None):
    if project_dir is not None:
        return Path(project_dir)
    return Path(__file__).resolve().parent.parent


def load_base(project_dir=None):
    root = _root(project_dir)
    z = np.load(root / 'data/processed/base.npz')
    meta = json.loads((root / 'data/processed/base_meta.json').read_text())
    return {'X': z['X'], 'y': z['y'], 'batch': z['batch'], 'split': z['split'],
            'feature_names': meta['feature_names'], 'class_names': meta['class_names']}


def list_scenarios(project_dir=None):
    root = _root(project_dir)
    return list(json.loads((root / 'data/scenarios/scenarios_meta.json').read_text()).keys())


def load_selected_features(project_dir=None):
    """Member 3 saves the GA result to results/tables/ga_selected_features.json as {"selected_idx": [...]}.
    Returns None (= use all 128 features) until that file exists."""
    p = _root(project_dir) / 'results/tables/ga_selected_features.json'
    return np.array(json.loads(p.read_text())['selected_idx']) if p.exists() else None


def get_scenario(name, project_dir=None, feature_idx=None):
    root = _root(project_dir)
    base = load_base(root)
    sc = np.load(root / 'data/scenarios/scenarios.npz')
    meta = json.loads((root / 'data/scenarios/scenarios_meta.json').read_text())[name]
    lab_key = f'{name}__labels'
    y_all = sc[lab_key] if lab_key in sc.files else base['y']
    X_all = base['X'] if feature_idx is None else base['X'][:, feature_idx]
    fnames = base['feature_names'] if feature_idx is None else [base['feature_names'][i] for i in feature_idx]
    out = {'name': name, 'meta': meta, 'feature_names': fnames, 'class_names': base['class_names'],
           'rare_class': meta.get('rare_class'), 'classes_seen': np.array(meta['classes_seen'])}
    for part in ['train', 'val', 'test', 'test_pure', 'adapt', 'adapt_newclass']:
        k = f'{name}__{part}_idx'
        if k in sc.files:
            idx = sc[k]
            out[f'idx_{part}'] = idx
            out[f'X_{part}'] = X_all[idx]
            out[f'y_{part}'] = y_all[idx]
            out[f'batch_{part}'] = base['batch'][idx]
    return out


def encode(y, classes_seen):
    """Map original labels to 0..k-1 (needed by XGBoost when a class is unseen). Unseen -> -1."""
    m = {int(c): i for i, c in enumerate(classes_seen)}
    return np.array([m.get(int(v), -1) for v in y])


def evaluate_predictions(y_true, y_pred, rare_class=None):
    """Unified metrics used by every member. Returns (summary dict, per-class DataFrame).
    macro metrics follow sklearn (classes present in y_true or y_pred); per-class table always lists all 6 classes."""
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                                 precision_recall_fscore_support)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(6)), zero_division=0)
    summary = {'accuracy': accuracy_score(y_true, y_pred),
               'macro_precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
               'macro_recall': recall_score(y_true, y_pred, average='macro', zero_division=0),
               'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0)}
    if rare_class is not None:
        summary['rare_class'] = int(rare_class)
        summary['n_rare'] = int(s[rare_class])
        summary['rare_recall'] = float(r[rare_class]) if s[rare_class] > 0 else float('nan')
    per_class = pd.DataFrame({'class_id': range(6), 'class': CLASS_NAMES, 'precision': p,
                              'recall': np.where(s > 0, r, np.nan), 'f1': f, 'support': s})
    return summary, per_class
