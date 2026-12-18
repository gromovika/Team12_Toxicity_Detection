"""Re-fit the original candidates and retain per-class scores for review."""
import argparse
import joblib
import numpy as np
import pandas as pd
from nlp_extension.study import ROOT, LABELS, env, load, paths, record, write
from nlp_extension.experiment import probs, select_weight, NAMES
from mlops.train import make_pipeline

def run(smoke=False):
    (train,val,test),spec = load(smoke)
    out,cache = paths(smoke)
    cache.mkdir(parents=True,exist_ok=True)
    models = []
    for name in NAMES:
        print('Training',name, flush=True)
        models.append(make_pipeline(name,42).fit(train.text_clean,train.label))
    pv = [probs(m,val.text_clean) for m in models]
    best,grid = select_weight(val.label,pv)
    w = best['nb_weight']
    joblib.dump((models,w),cache/'ensemble.joblib')
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(grid).to_csv(out/'weights.csv',index=False)
    for name,idx in [('nb',0),('lr',1),('ensemble',2)]:
        p = (pv+[w*pv[0]+(1-w)*pv[1]])[idx]
        report = dict(spec=spec,environment=env(),validation=record(name,out,'val',val.label,p),
                      parameters={'nb_weight':w,'lr_weight':1-w} if idx==2 else {'model':NAMES[idx]})
        write(out/(name+'.json'),report)
        print(name,report['validation'],flush=True)
    if not smoke:
        manual = pd.read_csv(ROOT/'reports/nlp/error_review_manual.csv')
        ids = manual.test_position.to_numpy()
        if not (test.iloc[ids].label.to_numpy() == manual.true.to_numpy()).all():
            raise ValueError('Архивные позиции не совпадают с текущей выборкой')
        texts = test.iloc[ids].text_clean
        p = w*probs(models[0],texts)+(1-w)*probs(models[1],texts)
        manual.rename(columns={'pred':'archive_prediction'},inplace=True)
        manual['current_prediction'] = np.array(LABELS)[p.argmax(1)]
        for col,label in enumerate(LABELS):
            manual['p_'+label] = p[:,col]
        manual['same_prediction'] = manual.archive_prediction==manual.current_prediction
        manual.to_csv(out/'review.csv',index=False)
        print('Archived examples checked:',len(ids),flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args().smoke)
