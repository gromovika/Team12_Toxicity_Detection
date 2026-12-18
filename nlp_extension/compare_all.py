"""Choose using validation only. Evaluate the held-out split afterwards."""
import argparse
import json
import joblib
import pandas as pd
from nlp_extension.experiment import probs
from nlp_extension.study import ROOT, choose, env, load, paths, record, write

NAMES = {'nb':'Naive Bayes','lr':'Logistic Regression','ensemble':'Ансамбль','cnn':'TextCNN','bert':'RuBERT-tiny2'}
KEYS = ['accuracy','macro_f1','weighted_f1','macro_ap_ovr','toxic_recall']

def publish(doc,section,content):
    start,end = '<!-- team12-'+section+' -->','<!-- /team12-'+section+' -->'
    old = doc.read_text(encoding='utf8')
    block = start+'\n'+content.strip()+'\n'+end
    if start in old and end in old:
        new = old.split(start)[0]+block+old.split(end)[-1]
    elif start not in old and end not in old:
        new = old.rstrip()+'\n\n'+block+'\n'
    else:
        raise ValueError(f'Проверьте границы раздела {section} в {doc}')
    doc.write_text(new,encoding='utf8')

def run(smoke=False,classic_only=False,device_name='auto',update_docs=False):
    if update_docs and (smoke or classic_only):
        raise ValueError('Нужен полный прогон')
    (_,_,test),spec = load(smoke)
    out,cache = paths(smoke)
    names = list(NAMES)[:3] if classic_only else list(NAMES)
    meta = {}
    for key in names:
        path = out/(key+'.json')
        if not path.exists():
            raise SystemExit(f'Сначала обучите {key} ({path.name})')
        m = json.loads(path.read_text())
        if m['spec'] != spec or m['environment'] != env():
            raise ValueError(f'Изменилось разбиение или окружение для {key}. Повторите обучение.')
        meta[key] = m
    validation = {k:v['validation'] for k,v in meta.items()}
    winner = choose(validation)
    stem = 'classic' if classic_only else 'comparison'
    write(out/(stem+'_selection.json'),dict(spec=spec,validation=validation,
          rule='max val macro-F1, tie val toxic recall, then val accuracy',candidate=winner,
          deployment='unchanged'))
    models,w = joblib.load(cache/'ensemble.joblib')
    pred = [probs(model,test.text_clean) for model in models]
    pred.append(w*pred[0]+(1-w)*pred[1])
    results = {}
    for i,k in enumerate(names):
        if i<3:
            p = pred[i]
        else:
            from nlp_extension.training import restore, device, probabilities
            dev = device(device_name)
            model,encode = restore(k,cache,meta[k],dev)
            p = probabilities(model,encode,test.text_clean,meta[k]['parameters']['batch_size'],dev)
            del model
        results[k] = record(k,out,'test',test.label,p)
    rows = []
    lines = ['## Сравнение моделей на корпусе ok.ru','',
             'Выбор по максимальному Macro-F1 на validation. При равенстве сравниваются recall угроз, затем accuracy. '
             'Все кандидаты обучались на одном train с seed 42. Ранее использованный test служит для итоговой оценки.',
             '','| Выборка | Модель | Accuracy | Macro-F1 | Weighted-F1 | PR-AUC¹ | Recall toxic |',
             '|---|---|---:|---:|---:|---:|---:|']
    for part,metrics in [('validation',validation),('test',results)]:
        for key in names:
            entries = {col:metrics[key][col] for col in KEYS}
            rows.append(dict(split=part,model=NAMES[key],**entries))
            lines.append('| '+part+' | '+NAMES[key]+' | '+' | '.join(f'{v:.4f}' for v in entries.values())+' |')
    lines += ['','¹ Average precision для каждого класса против остальных, затем невзвешенное среднее по трём классам. '
              'ROC-AUC также применима к многоклассовым данным, но в этом сравнении для редких классов выбрана AP.',
              '',f'Кандидат для бота по validation — **{NAMES[winner]}** (Macro-F1 {validation[winner]["macro_f1"]:.4f}). '
              'До проверки задержки, полноты обнаружения угроз и интеграционных тестов в API сохраняется исходная Logistic Regression.']
    if not classic_only:
        for key in ['cnn','bert']:
            m = meta[key]
            lines += ['',f'**{NAMES[key]}**. Лучшая эпоха {m["best_epoch"]}. Параметры `{json.dumps(m["parameters"],ensure_ascii=False)}`.']
    lines += ['','Окружение запуска — `'+json.dumps(env())+'`.']
    table = pd.DataFrame(rows)
    table.to_csv(out/(stem+'.csv'),index=False)
    write(out/(stem+'.json'),dict(spec=spec,validation=validation,test=results,selected=winner,environment=env()))
    content = '\n'.join(lines)
    if smoke:
        content = '**ПРОБНЫЙ ЗАПУСК. ДЛЯ ОТЛАДКИ.**\n\n'+content
    (out/(stem+'.md')).write_text(content+'\n',encoding='utf8')
    print(table.to_string(index=False))
    if update_docs:
        for file in ['README.md','docs/NLP_FINAL_REPORT_RU.md']:
            publish(ROOT/file,'models',content)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--classic-only',action='store_true')
    p.add_argument('--device',default='auto')
    p.add_argument('--update-docs',action='store_true')
    run(**{('device_name' if k=='device' else k):v for k,v in vars(p.parse_args()).items()})
