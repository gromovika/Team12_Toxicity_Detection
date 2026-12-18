"""Team12. Парная проверка на синтетической речи Milena без сети и обучения.
Запуск из корня проекта после run_study.py full. Только доверенные локальные веса.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from datetime import datetime, timezone

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT/'app')]
os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import joblib
import numpy as np
from mlops.data import normalize_text
from nlp_extension.study import LABELS, paths, env
from voice_audio import Recognizer, wer_counts

OUT, CACHE = paths(False)
REPORTS = ROOT/'reports/telegram'
GROUPS = ('reference','no_punctuation','clean','noise_10db')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inputs():
    records = {r['file']:r for r in read(REPORTS/'asr_milena.json')['samples']}
    recognizer = Recognizer(ROOT/'data/vosk-model-small-ru-0.22')
    rows = []
    for i in range(1,13):
        ref = records[f'{i:02d}_clean.wav']
        base = dict(id=i, reference=ref['reference'], expected=ref['label'])
        rows.append(dict(**base, group='reference', text=ref['reference']))
        rows.append(dict(**base, group='no_punctuation', text=re.sub(r'[^\w\s]', '', ref['reference'])))
        for suffix, group in [('clean','clean'),('noisy','noise_10db')]:
            name = f'{i:02d}_{suffix}.wav'
            source = ROOT/'data/voice_synthetic_milena'/name
            item = records[name]
            if (item['reference'],item['label'],item['condition']) != (ref['reference'],ref['label'],group):
                raise ValueError('Проверьте соответствие пар ' + name)
            text, duration = recognizer.transcribe(source)
            errors, words = wer_counts(ref['reference'], text)
            rows.append(dict(**base, group=group, text=text, file=name, seconds=duration,
                             sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                             word_errors=errors, reference_words=words))
        print(f'Vosk {2*i}/24', flush=True)
    return rows


def models(rows):
    from nlp_extension.training import device, restore, probabilities
    from nlp_extension.experiment import probs
    texts = [normalize_text(r['text']) for r in rows]
    lr = joblib.load(ROOT/'artifacts/baseline_model.joblib')
    yield 'LR API', probs(lr, [r['text'] for r in rows])
    models, weight = joblib.load(CACHE/'ensemble.joblib')
    p, q = [probs(model, texts) for model in models]
    yield 'NB', p
    yield 'LR study', q
    yield 'Ensemble', weight*p + (1-weight)*q
    cpu = device('cpu')
    for key, name in [('cnn','TextCNN'),('bert','RuBERT-tiny2')]:
        report = read(OUT/(key+'.json'))
        if report['spec'] != read(OUT/'comparison.json')['spec']:
            raise ValueError('Проверьте разбиение ' + key)
        net, encode = restore(key, CACHE, report, cpu)
        if key == 'bert' and [net.config.id2label[i] for i in range(len(LABELS))] != LABELS:
            raise ValueError('Порядок меток не совпадает')
        yield name, probabilities(net, encode, texts, 1, cpu)


def evaluate(rows, scores):
    rows_by_key = {(r["id"],r["group"]):r for r in rows}
    details = []
    print('Модель          Исходный   Без пункт.    Чистый     Шум  | угрозы чист./шум')
    for model, array in scores:
        if (array.shape != (len(rows), len(LABELS)) or not np.isfinite(array).all()
                or np.any(array < 0) or not np.allclose(array.sum(1),1,atol=1e-5)):
            raise ValueError('Ошибка вероятностей ' + model)
        by_group = {g:[] for g in GROUPS}
        for row, values in zip(rows,array,strict=True):
            scores_by_class = dict(zip(LABELS,map(float,values),strict=True)) if row['text'].strip() else {}
            label = max(scores_by_class,key=scores_by_class.get) if scores_by_class else 'no_speech'
            entry = dict(**row, model=model, prediction=label, correct=label==row['expected'],
                         confidence=scores_by_class.get(label), probabilities=scores_by_class)
            by_group[row['group']].append(entry)
        counts, threats = [], []
        for g, items in by_group.items():
            toxic = [r for r in items if r['expected']=='toxic']
            correct = sum(r['correct'] for r in items)
            found = sum(r['correct'] for r in toxic)
            counts.append(f'{correct}/{len(items)}')
            threats.append(f'{found}/{len(toxic)}')
            details.append(dict(model=model,group=g,correct=correct,n=len(items),
                                threats_found=found,threats_total=len(toxic),
                                empty=sum(r['prediction']=='no_speech' for r in items)))
            for r in items:
                rows_by_id = rows_by_key[(r['id'],g)]
                rows_by_id.setdefault('models',{})[model] = {k:r[k] for k in ('prediction','correct','confidence','probabilities')}
        print(f'{model:<15}' + ''.join(f'{x:>11}' for x in counts) + '  |  ' + '  '.join(threats[2:]))
    return details, rows_by_key


def main():
    rows = inputs()
    for g in GROUPS[2:]:
        items = [r for r in rows if r['group']==g]
        print(g, 'WER', format(sum(r['word_errors'] for r in items)/sum(r['reference_words'] for r in items),'.1%'),
              '| без ошибок в словах', sum(r['word_errors']==0 for r in items), '/',len(items))
    details, rows_by_key = evaluate(rows, models(rows))
    for i in (5,9):
        print(f'{i:02d} RuBERT | исходный, без пунктуации, чистый, шум')
        for g in GROUPS:
            r = rows_by_key[i,g]
            pred = r['models']['RuBERT-tiny2']
            print(g, '|',r['text'],'|',r['expected'],'->',pred['prediction'],round(pred['confidence'] or 0,4))
    dst = REPORTS/('voice_audit_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    dst.mkdir(exist_ok=False)
    payload = dict(source='synthetic_macos_milena',asr='vosk-model-small-ru-0.22',
                   scope='12 paired phrases; diagnostics only; no model selection; empty ASR counts as a miss',
                   environment=env(), groups=GROUPS, summary=details, samples=rows)
    (dst/'results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    with (dst/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    print('VOICE AUDIT OK',dst.relative_to(ROOT))


if __name__ == '__main__':
    main()
