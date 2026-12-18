"""Common data contract, evaluation and validation-only selection."""
from pathlib import Path
import hashlib
import json
import platform
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from mlops.data import CLASSES, read_labeled_dataset, dataset_sha256, split_like_original

ROOT = Path(__file__).resolve().parents[1]
LABELS = list(CLASSES)
SEED = 42

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)

def env():
    result = {'python':platform.python_version(), 'system':platform.system(), 'arch':platform.machine()}
    for pkg in ['torch','numpy','scikit-learn','transformers','pandas','tokenizers','huggingface_hub','safetensors','joblib']:
        try:
            result[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return result

def load(smoke=False):
    data = ROOT / 'data/dataset.txt.zip'
    if not data.exists():
        data = ROOT / 'data/dataset.txt'
    sha = dataset_sha256(data)
    expected = json.loads((ROOT/'artifacts/baseline_metadata.json').read_text())
    if sha != expected['dataset_sha256']:
        raise ValueError('Корпус отличается от baseline. Проверьте data/dataset.txt.zip.')
    frame,_ = read_labeled_dataset(data)
    parts = split_like_original(frame, SEED)
    if list(map(len,parts)) != [expected[k] for k in ('train_rows','val_rows','test_rows')]:
        raise ValueError('Изменились размеры выборок')
    if smoke:
        parts = [train_test_split(p,train_size=n,random_state=SEED,stratify=p.label)[0]
                 for p,n in zip(parts,[480,180,180])]
    digest = hashlib.sha256()
    for part in parts:
        digest.update(np.asarray(part.index,dtype='<i8').tobytes())
    spec = dict(dataset_sha256=sha,split_sha256=digest.hexdigest(),seed=SEED,
                classes=LABELS,sizes=list(map(len,parts)),mode='smoke' if smoke else 'full')
    print(spec['mode'], 'train / val / test',spec['sizes'], flush=True)
    return parts, spec

def score(y,p):
    y = np.asarray(y)
    p = np.asarray(p)
    if set(y) != set(LABELS) or p.shape != (len(y),len(LABELS)) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError('Проверьте классы и вероятности')
    onehot = (y[:,None] == np.array(LABELS)[None,:]).astype(int)
    pred = np.array(LABELS)[p.argmax(1)]
    return dict(accuracy=float(accuracy_score(y,pred)),
                macro_f1=float(f1_score(y,pred,labels=LABELS,average='macro',zero_division=0)),
                weighted_f1=float(f1_score(y,pred,labels=LABELS,average='weighted',zero_division=0)),
                macro_ap_ovr=float(average_precision_score(onehot,p,average='macro')),
                toxic_recall=float(recall_score(y,pred,labels=['toxic'],average=None,zero_division=0)[0]),
                confusion_matrix=confusion_matrix(y,pred,labels=LABELS).tolist())

def record(name,folder,part,y,p):
    metrics = score(y,p)
    folder.mkdir(parents=True,exist_ok=True)
    table = pd.DataFrame(metrics['confusion_matrix'],index=LABELS,columns=LABELS)
    table.to_csv(folder/f'{name}_{part}_matrix.csv',index_label='actual / predicted')
    return metrics

def paths(smoke):
    mode = 'smoke' if smoke else 'full'
    return ROOT/'reports/deep'/mode, ROOT/'data/team12_runs'/mode

def choose(validation):
    return max(sorted(validation), key=lambda k:(validation[k]['macro_f1'], validation[k]['toxic_recall'],validation[k]['accuracy']))
