"""Reproduce the selected Telegram preview pilot from the published train parquet.
Labels are provisional assistant annotations, not independent human ground truth.
"""
import argparse, hashlib, json, sys, urllib.request
from pathlib import Path
import joblib, pandas as pd, sklearn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from mlops.data import normalize_text
URL='https://huggingface.co/datasets/r9zhenka/telegram-post-comments_data/resolve/a4854de/data/train-00000-of-00001.parquet'

def main():
    p=argparse.ArgumentParser();p.add_argument('--parquet',type=Path,default=Path('data/telegram_public/train.parquet'));p.add_argument('--model',type=Path,default=Path('artifacts/baseline_model.joblib'));p.add_argument('--pilot',type=Path,default=Path('reports/telegram/preview_pilot.json'));p.add_argument('--out',type=Path,default=Path('reports/telegram/preview_pilot_local.json'));a=p.parse_args()
    if not a.parquet.exists():
        a.parquet.parent.mkdir(parents=True,exist_ok=True); tmp=a.parquet.with_suffix('.partial');urllib.request.urlretrieve(URL,tmp);tmp.replace(a.parquet)
    d=pd.read_parquet(a.parquet,columns=['comment']); lookup={hashlib.sha256(normalize_text(t).encode()).hexdigest():normalize_text(t) for t in d.comment.dropna() if isinstance(t,str)}
    pilot=json.loads(a.pilot.read_text()); records=pilot['rows']; missing=[r['preview_line'] for r in records if r['normalized_text_sha256'] not in lookup]
    if missing: raise ValueError(f'Preview fingerprints not found for lines {missing}; dataset version or formatting differs; no metrics calculated.')
    texts=[lookup[r['normalized_text_sha256']] for r in records]; y=[r['provisional_label'] for r in records];model=joblib.load(a.model);pred=model.predict(texts);labels=pilot['class_order']
    out={'source':pilot['source'],'scope':pilot['scope'],'n':len(y),'sklearn_version':sklearn.__version__,'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=labels,average='macro',zero_division=0),'confusion_matrix':confusion_matrix(y,pred,labels=labels).tolist(),'classification_report':classification_report(y,pred,labels=labels,output_dict=True,zero_division=0)}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='classification_report'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
