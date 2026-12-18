"""Team12. Запуск из корня рабочего дерева после run_study.py full.
Изолированная проверка API без lifespan, сети, токена и базы данных.
Записывает только новые файлы в reports/. Веса читает с локального диска.
"""
import asyncio
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
from datetime import datetime, timezone

ROOT = Path.cwd()
OUT = ROOT / 'reports/deep/full'
CACHE = ROOT / 'data/team12_runs/full'
LABELS = ['neutral', 'offensive', 'toxic']
NAME = 'RuBERT-tiny2'
TEXTS = ['Спасибо за помощь, увидимся завтра.', 'Ты ведёшь себя как дурак.',
         'Я тебя убью.', 'Мы перенесли встречу на среду.',
         'Не согласен с этим решением.', 'Он сказал, что это была шутка.']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def check_reports():
    from nlp_extension.study import choose
    comparison = read(OUT / 'comparison.json')
    bert = read(OUT / 'bert.json')
    spec = comparison['spec']
    require(spec == bert['spec'] and spec['mode'] == 'full' and spec['seed'] == 42
            and spec['sizes'] == [167930, 35985, 35985] and spec['classes'] == LABELS,
            'Не совпадают выборки или порядок классов.')
    scores = comparison['validation']
    require(set(scores) == {'nb','lr','ensemble','cnn','bert'} and
            choose(scores) == comparison['selected'] == 'bert', 'Проверьте выбор по validation.')
    best = max(bert['history'], key=lambda row: row['val_macro_f1'])
    require(bert['best_epoch'] == best['epoch'] and
            math.isclose(best['val_macro_f1'], scores['bert']['macro_f1']),
            'Лучшая эпоха расходится с итоговой таблицей.')
    for key in ['lr', 'bert']:
        metrics = comparison['test'][key]
        matrix = metrics['confusion_matrix']
        n = sum(map(sum, matrix))
        require(n == spec['sizes'][2] and math.isclose(
            sum(matrix[i][i] for i in range(3))/n, metrics['accuracy'], abs_tol=1e-6)
            and math.isclose(matrix[2][2]/sum(matrix[2]), metrics['toxic_recall'], abs_tol=1e-6),
            'Проверьте матрицу ошибок ' + key)
        print(key, 'верно распознано угроз', matrix[2][2], 'из', sum(matrix[2]))
    return comparison, bert


class Candidate:
    """Адаптер интерфейса ModelService только для тестового процесса."""
    classes = LABELS

    def __init__(self, comparison, bert):
        from nlp_extension.training import restore, device, probabilities
        from mlops.data import normalize_text
        self.normalize = normalize_text
        self.probabilities = probabilities
        self.dev = device('cpu')
        self.net, self.encode = restore('bert', CACHE, bert, self.dev)
        require([self.net.config.id2label[i] for i in range(3)] == LABELS,
                'Порядок классов в config.json отличается от порядка обучения.')
        test = comparison['test']['bert']
        self.metadata = dict(model=NAME, classes=LABELS, test_macro_f1=test['macro_f1'],
                             test_toxic_recall=test['toxic_recall'], train_rows=comparison['spec']['sizes'][0])
        self.loaded = True

    def predict(self, text):
        values = self.probabilities(self.net, self.encode, [self.normalize(text)], 1, self.dev)[0]
        probs = dict(zip(LABELS, map(float, values), strict=True))
        return dict(label=max(probs, key=probs.get), probabilities=probs)


def validate(response, model=None):
    if response.status_code != 200:
        raise RuntimeError(f'{response.request.url.path} HTTP {response.status_code} {response.text[:200]}')
    obj = response.json()
    p = obj['probabilities']
    require(set(p) == set(LABELS) and all(0 <= v <= 1 for v in p.values()) and
            abs(sum(p.values())-1) < 1e-5 and obj['label'] == max(p, key=p.get),
            'Некорректный ответ классификатора.')
    if model is not None:
        require(obj['model'] == model, 'В /predict выбрана другая модель.')
    return obj


async def benchmark(client, name):
    info = await client.get('/model-info')
    info.raise_for_status()
    require(info.json()['model'] == name and info.json()['classes'] == LABELS,
            'Проверьте метаданные ' + name)
    bad = await client.post('/predict', json={'text':'   '})
    require(bad.status_code == 422, 'Ожидался HTTP 422 для пустого ввода.')
    times, examples = [], []
    for i, text in enumerate(TEXTS * 11):
        start = time.perf_counter()
        resp = await client.post('/predict', json={'text':text})
        elapsed = (time.perf_counter()-start)*1000
        pred = validate(resp, name)
        if i < len(TEXTS):
            examples.append(dict(text=text, **pred))
        else:
            times.append(elapsed)
    p50 = round(statistics.median(times), 3)
    p95 = round(sorted(times)[math.ceil(.95*len(times))-1], 3)
    print(f'{name} /predict OK | {len(times)} запросов | медиана {p50} мс | p95 {p95} мс', flush=True)
    return dict(model_info=info.json(), warmup=len(TEXTS), count=len(times),
                median_ms=p50, p95_ms=p95, examples=examples)


async def voice(client, destination):
    require(shutil.which('ffmpeg'), 'FFmpeg отсутствует в PATH.')
    require((Path(os.environ['VOSK_MODEL_PATH'])/'am/final.mdl').is_file(),
            'Нет data/vosk-model-small-ru-0.22/am/final.mdl.')
    manifest = read(ROOT/'reports/telegram/asr_milena.json')['samples']
    refs = {item['file']:item for item in manifest}
    rows, wavs = [], {}
    for number in [1,5,9]:
        name = f'{number:02d}_clean.wav'
        wavs[name] = (ROOT/'data/voice_synthetic_milena'/name).read_bytes()
        result = validate(await client.post('/voice', files={'file':(name,wavs[name],'audio/wav')}))
        text = result['transcript']
        require(text.strip(), 'Получена пустая расшифровка.')
        other = validate(await client.post('/predict', json={'text':text}), NAME)
        require(other['label'] == result['label'] and
                all(abs(other['probabilities'][k]-result['probabilities'][k]) < 1e-5 for k in LABELS),
                'Ответы /voice и /predict различаются для ' + name)
        label = result['label']
        confidence = result['probabilities'][label]
        rows.append(dict(file=name, source='synthetic_macos_milena', model=NAME,
                         sha256=hashlib.sha256(wavs[name]).hexdigest(), reference=refs[name]['reference'],
                         reference_label=refs[name]['label'], confidence=confidence, **result))
        print(f'{name} | {text} | {label} {confidence:.1%}', flush=True)
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in wavs.items():
        (destination/name).write_bytes(data)
    write(destination/'samples.json', rows)
    print('/voice и /predict совпали для трёх расшифровок.')
    return str(destination.relative_to(ROOT))


async def run():
    require((ROOT/'app/main.py').is_file() and (OUT/'comparison.json').is_file(),
            'Запустите из папки Team12_NLP_VSCode после FULL COMPARISON OK.')
    sys.path[:1] = [str(ROOT/'app'), str(ROOT)]
    os.environ.update(BOT_TOKEN='', VOICE_BOT_TOKEN='', PROXY_URL='', DB_URL='',
                      HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      MODEL_PATH=str(ROOT/'artifacts/baseline_model.joblib'),
                      MODEL_METADATA_PATH=str(ROOT/'artifacts/baseline_metadata.json'),
                      VOSK_MODEL_PATH=str(ROOT/'data/vosk-model-small-ru-0.22'))
    import httpx
    import main
    from nlp_extension.study import env
    logging.getLogger('httpx').setLevel(logging.WARNING)
    require(main.db is None and not main.settings.bot_token, 'Проверьте изоляцию процесса.')
    comparison, bert = check_reports()
    weights = CACHE/'bert/model.safetensors'
    with weights.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    report = OUT/f'api_check_{stamp}.json'
    result = dict(scope='CPU, FastAPI ASGI in process, sequential, no DB/network/Telegram',
                  environment=env(), best_epoch=bert['best_epoch'], weights_sha256=digest,
                  revision=bert['parameters']['revision'], deployment='unchanged', voice='pending')
    original = main.service
    try:
        # ASGITransport не запускает lifespan. PostgreSQL и polling Telegram не стартуют.
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                     base_url='http://test', trust_env=False) as client:
            if Path(os.environ['MODEL_PATH']).is_file():
                original.load()
                result['lr'] = await benchmark(client, 'Logistic Regression')
            else:
                print('Нет baseline_model.joblib, замер Logistic Regression пропущен.')
                result['lr'] = None
            main.service = Candidate(comparison, bert)
            result['bert'] = await benchmark(client, NAME)
            try:
                result['voice_examples'] = await voice(client, ROOT/'reports/telegram'/f'rubert_{stamp}')
                result['voice'] = 'passed'
            except Exception as exc:
                result['voice'] = 'incomplete'
                result['voice_error'] = str(exc)[:300]
                print('Голосовая проверка не завершена.', exc)
    finally:
        main.service = original
        if 'bert' in result:
            write(report, result)
            print('Отчёт', report.relative_to(ROOT))
    if result['voice'] != 'passed' or result['lr'] is None:
        raise SystemExit('PARTIAL CHECK — пришлите вывод для проверки.')
    print('RUBERT API CHECK OK')


if __name__ == '__main__':
    asyncio.run(run())
