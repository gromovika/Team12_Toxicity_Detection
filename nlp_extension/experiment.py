"""Independent NLP experiment. No modification of API, baseline or existing files."""
from __future__ import annotations
import argparse, json, re, sys, zipfile
from pathlib import Path
from collections import Counter
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, cohen_kappa_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mlops.data import CLASSES, LABEL_MAP, normalize_text, read_labeled_dataset, split_like_original, dataset_sha256
from mlops.train import make_pipeline
NAMES=('Naive Bayes','Logistic Regression')

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def flags(t):
    return {'url':bool(re.search(r'https?://|www\.|t\.me/',t,re.I)), 'mention':bool(re.search(r'(?<!\w)@\w{2,}',t)), 'replacement_char':'\ufffd' in t, 'no_letters':not bool(re.search(r'[A-Za-zА-Яа-яЁё]',t)), 'repeated_punctuation':bool(re.search(r'[!?.,]{3,}',t)), 'emoji_like':bool(re.search(r'[\U0001F300-\U0001FAFF\u2600-\u27BF]',t)), 'mixed_scripts':bool(re.search(r'[A-Za-z]',t) and re.search(r'[А-Яа-яЁё]',t)), 'negation':bool(re.search(r'\b(?:не|нет|нельзя|никогда)\b',t,re.I))}

def audit(path,frame,splits,skipped):
    total=0; labels=Counter(); invalid=0; multi=0; bad_utf=0; empty=0; counts=Counter(); flagged=0; lengths=[]
    z=zipfile.ZipFile(path) if path.suffix.lower()=='.zip' else None
    stream=z.open(next(n for n in z.namelist() if n.lower().endswith('.txt'))) if z else path.open('rb')
    try:
        for raw in stream:
            total+=1
            try: line=raw.decode('utf-8').strip()
            except UnicodeDecodeError: bad_utf+=1; line=raw.decode('utf-8',errors='replace').strip()
            m=re.match(r'^__label__(\S+)(?:\s+(.*))?$',line)
            if not m: invalid+=1; continue
            label,t=m.group(1).replace('__label__',''),m.group(2) or ''; labels[label]+=1; empty+=int(not t.strip())
            if len(label.split(','))>1 and all(l in LABEL_MAP for l in label.split(',')): multi+=1
            elif label not in LABEL_MAP: invalid+=1
            f=flags(t); counts.update(k for k,v in f.items() if v); flagged+=int(any(v for k,v in f.items() if k!='negation')); lengths.append(len(t))
    finally:
        stream.close()
        if z: z.close()
    clean=frame.assign(text_clean=frame.text.map(normalize_text)); clean=clean[clean.text_clean.ne('')]
    conflicts=clean.groupby('text_clean').label.nunique(); bad=clean.text_clean.isin(conflicts[conflicts>1].index); good=clean[~bad]
    n=len(lengths); all_clean=pd.concat(splits)
    return {'source':'Toxic Russian Comments (ok.ru)','dataset_sha256':dataset_sha256(path),'source_rows':total,'source_labels':dict(labels),'multilabel_rows':multi,'invalid_label_or_format_rows':invalid,'empty_text_rows':empty,'invalid_utf8_rows':bad_utf,'parser_excluded_rows':skipped,'parsed_single_label_rows':len(frame),'empty_after_normalization':len(frame)-len(clean),'conflicting_rows':int(bad.sum()),'duplicate_rows_after_conflicts':len(good)-good.text_clean.nunique(),'clean_unique_rows':len(all_clean),'split':dict(zip(('train','validation','test'),map(len,splits))),'class_counts':all_clean.label.value_counts().to_dict(),'length_chars':dict(zip(('min','median','p90','p99','max'),np.percentile(lengths,[0,50,90,99,100]))),'flag_denominator':n,'flags':{k:{'count':counts[k],'share':counts[k]/n} for k in flags('')},'format_noise_proxy':{'count':flagged,'share':flagged/n,'unflagged_share':1-flagged/n,'definition':'At least one of URL, mention, replacement char, no letters, repeated punctuation, emoji-like symbol, mixed scripts. Not an annotation error.'}}

def probs(m,text):
    return m.predict_proba(text)[:,[list(m.classes_).index(c) for c in CLASSES]]
def predict(p): return np.asarray(CLASSES)[p.argmax(axis=1)]
def scores(y,p):
    pred=predict(p); return {'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=CLASSES,average='macro',zero_division=0)}
def metrics(y,p):
    pred=predict(p); return {**scores(y,p),'classification_report':classification_report(y,pred,labels=CLASSES,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(y,pred,labels=CLASSES).tolist()}
def select_weight(y,ps):
    grid=[]
    for i in range(1,20):
        w=i/20; s=scores(y,w*ps[0]+(1-w)*ps[1]); grid.append({'nb_weight':w,'lr_weight':1-w,**s})
    best=max(grid,key=lambda x:(x['macro_f1'],x['accuracy'],-abs(x['nb_weight']-.5)))
    return best,grid

def review_policy(y_val,p_val,y_test,p_test):
    # Validation-only selection of an abstention threshold; not a deletion policy.
    def summary(y,p,t):
        pred=predict(p); accepted=p.max(axis=1)>=t; y=np.asarray(y)
        return {'threshold':t,'coverage':float(accepted.mean()),'accepted_count':int(accepted.sum()),'review_count':int((~accepted).sum()),'accepted_accuracy':float((pred[accepted]==y[accepted]).mean()) if accepted.any() else None,'accepted_wrong':int(((pred!=y)&accepted).sum()),'accepted_threat_as_neutral':int(((y=='toxic')&(pred=='neutral')&accepted).sum())}
    grid=[summary(y_val,p_val,float(t)/20) for t in range(7,20)]
    eligible=[s for s in grid if s['accepted_accuracy'] is not None and s['accepted_accuracy']>=.97]
    if not eligible: return {'target_accepted_accuracy':.97,'validation_grid':grid,'selected':None,'test':None}
    best=max(eligible,key=lambda s:(s['coverage'],-s['threshold']))
    return {'target_accepted_accuracy':.97,'validation_grid':grid,'selected':best,'test':summary(y_test,p_test,best['threshold'])}

def diagnostics(test,p,out):
    d=pd.DataFrame({'text':test.text_clean.to_numpy(),'true':test.label.to_numpy(),'pred':predict(p),'confidence':p.max(axis=1)}); d['correct']=d.true==d.pred
    f=pd.DataFrame([flags(t) for t in d.text]); d=pd.concat([d,f],axis=1); d['tokens']=d.text.str.split().str.len(); d['length_group']=pd.cut(d.tokens,[0,2,5,10,20,np.inf],labels=['1–2','3–5','6–10','11–20','21+'],include_lowest=True)
    rows=[]
    for k in [*f.columns,'length_group']:
        for v,g in d.groupby(k,observed=True): rows.append({'feature':k,'value':str(v),'n':len(g),'errors':int((~g.correct).sum()),'error_rate':float((~g.correct).mean())})
    pd.DataFrame(rows).to_csv(out/'error_slices.csv',index=False)
    errors=d[~d.correct]; errors.groupby(['true','pred']).confidence.agg(['count','mean','median']).reset_index().to_csv(out/'error_pairs.csv',index=False)
    rows=[]
    for (a,b),g in errors.groupby(['true','pred']):
        for i,r in g.sample(min(8,len(g)),random_state=42).iterrows(): rows.append({'test_position':int(i),'true':a,'pred':b,'confidence':r.confidence,'tokens':int(r.tokens),'feature_flags':','.join(k for k in f if bool(r[k]))})
    pd.DataFrame(rows).to_csv(out/'error_review_ids.csv',index=False)
    return d

def telegram_eval(path,models,w,original,out):
    d=pd.read_csv(path,keep_default_na=False,dtype=str); required={'text','label','source','date','group_id'}
    if not required.issubset(d) or d.empty: raise ValueError('Nonempty CSV required with columns '+str(sorted(required)))
    if not d.source.str.lower().eq('telegram').all() or not d.label.isin(CLASSES).all(): raise ValueError('Incorrect source or labels')
    dates=pd.to_datetime(d.date,errors='coerce',utc=True,format='mixed')
    if dates.isna().any() or d.group_id.str.strip().eq('').any(): raise ValueError('Invalid date/group')
    d['date']=dates; before=len(d); d['text_clean']=d.text.map(normalize_text); d=d[d.text_clean.ne('')].copy()
    conflict=d.groupby('text_clean').label.nunique(); d=d[~d.text_clean.isin(conflict[conflict>1].index)].drop_duplicates('text_clean'); d=d[~d.text_clean.isin(original)]
    if d.empty or set(d.label)!=set(CLASSES): raise ValueError('Independent Telegram evaluation requires all classes after cleaning')
    ps=[probs(m,d.text_clean) for m in models]; p=w*ps[0]+(1-w)*ps[1]
    report={'source':'Telegram (provenance supplied by team)','raw_rows':before,'rows':len(d),'class_counts':d.label.value_counts().to_dict(),'groups':d.group_id.nunique(),'date_min':str(d.date.min()),'date_max':str(d.date.max()),'models':{n:metrics(d.label,x) for n,x in zip(NAMES,ps)},'ensemble':metrics(d.label,p)}
    if {'label_a','label_b'}.issubset(d) and d.label_a.isin(CLASSES).all() and d.label_b.isin(CLASSES).all(): report['annotation_kappa']=cohen_kappa_score(d.label_a,d.label_b,labels=CLASSES)
    save(out/'telegram_metrics.json',report); return report

def run(data,out,reuse=False,telegram=None,tracking_uri=None):
    data=Path(data); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    frame,skipped=read_labeled_dataset(data); train,val,test=split_like_original(frame,42); sha=dataset_sha256(data)
    save(out/'dataset_quality.json',audit(data,frame,(train,val,test),skipped)); print('Audit complete',flush=True)
    models=[]; origins=[]; pv=[]
    for name,suffix in zip(NAMES,('nb','logreg')):
        if reuse:
            meta=json.loads((ROOT/'artifacts'/f'candidate_{suffix}_metadata.json').read_text()); assert meta['dataset_sha256']==sha and meta['seed']==42 and meta['train_rows']==len(train) and meta['val_rows']==len(val) and meta['test_rows']==len(test) and meta['model']==name
            m=joblib.load(ROOT/'artifacts'/f'candidate_{suffix}_model.joblib'); origin='trusted archived candidate, metadata matched'
        else: m=make_pipeline(name,42); m.fit(train.text_clean,train.label); origin='trained on train split'
        models.append(m); origins.append(origin); pv.append(probs(m,val.text_clean)); print(name,scores(val.label,pv[-1]),flush=True)
    best,grid=select_weight(val.label,pv); w=best['nb_weight']; pd.DataFrame(grid).to_csv(out/'validation_weights.csv',index=False); print('weights',best,flush=True)
    pt=[probs(m,test.text_clean) for m in models]; p=w*pt[0]+(1-w)*pt[1]
    report={'sklearn_version':sklearn.__version__,'dataset_sha256':sha,'seed':42,'classes':list(CLASSES),'models':{n:{'origin':o,'validation':scores(val.label,a),'test':metrics(test.label,b)} for n,o,a,b in zip(NAMES,origins,pv,pt)},'ensemble':{'weights':dict(zip(NAMES,(w,1-w))),'selection':'validation macro-F1, tie accuracy then closeness to equal, 19 positive pairs step .05','validation':scores(val.label,w*pv[0]+(1-w)*pv[1]),'test':metrics(test.label,p)},'uniform_ensemble':{'validation':scores(val.label,(pv[0]+pv[1])/2),'test':metrics(test.label,(pt[0]+pt[1])/2)},'test_scope':'Existing fixed ok.ru benchmark, not a new independent holdout or Telegram test.'}
    report['review_policy']=review_policy(val.label,w*pv[0]+(1-w)*pv[1],test.label,p)
    save(out/'ensemble_metrics.json',report); diagnostics(test,p,out)
    if telegram: telegram_eval(telegram,models,w,set(pd.concat([train,val,test]).text_clean),out)
    if tracking_uri:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri); mlflow.set_experiment('team12-toxicity-nlp')
        with mlflow.start_run(run_name='weighted-soft-voting'):
            mlflow.log_params({'seed':42,'dataset_sha256':sha,'sklearn_version':sklearn.__version__,'nb_weight':w,'lr_weight':1-w})
            mlflow.log_metrics({f'{s}_{k}':float(report['ensemble'][s][k]) for s in ('validation','test') for k in ('accuracy','macro_f1')})
            for f in ('dataset_quality.json','ensemble_metrics.json','validation_weights.csv','error_slices.csv','error_pairs.csv','error_review_ids.csv'): mlflow.log_artifact(str(out/f))
    print('Done',out,flush=True); return report
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=ROOT/'data/dataset.txt.zip'); p.add_argument('--out',type=Path,default=ROOT/'reports/nlp_local'); p.add_argument('--reuse-archived-candidates',action='store_true'); p.add_argument('--telegram',type=Path); p.add_argument('--tracking-uri'); a=p.parse_args(); run(a.data,a.out,a.reuse_archived_candidates,a.telegram,a.tracking_uri)
