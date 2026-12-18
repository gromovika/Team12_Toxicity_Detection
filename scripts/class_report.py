"""Recompute the class metrics from the full split, without fitting any model."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

LABELS = ['neutral', 'offensive', 'toxic']
NAMES = {'nb': 'Naive Bayes', 'lr': 'Logistic Regression', 'ensemble': 'Ансамбль',
         'cnn': 'TextCNN', 'bert': 'RuBERT-tiny2'}
ROOT = Path(__file__).resolve().parents[1]


def check(value, problem):
    if not value:
        raise ValueError(problem)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def metrics(matrix):
    check(len(matrix) == 3 and all(len(row) == 3 and
          all(type(v) is int and v >= 0 for v in row) for row in matrix), 'Размер или значения матрицы')
    result = []
    for i, label in enumerate(LABELS):
        true_positive = matrix[i][i]
        count = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        precision = true_positive / predicted if predicted else 0.
        recall = true_positive / count if count else 0.
        f1 = 2*true_positive / (count+predicted) if count+predicted else 0.
        result.append((label, precision, recall, f1, count))
    return result


def build(root):
    folder = root/'reports/deep/full'
    data = read(folder/'comparison.json')
    spec = data['spec']
    check(spec['mode'] == 'full' and spec['seed'] == 42 and spec['classes'] == LABELS
          and spec['sizes'] == [167930, 35985, 35985], 'Нужны полные результаты эксперимента.')
    check(set(data['validation']) == set(data['test']) == set(NAMES), 'Требуются пять моделей.')
    winner = max(sorted(NAMES), key=lambda k: tuple(data['validation'][k][col]
                 for col in ('macro_f1','toxic_recall','accuracy')))
    check(winner == data['selected'] == 'bert', 'Валидация и выбранная модель расходятся.')
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['split','model','class','precision','recall','f1','support'])
    lines = ['## Поклассные результаты на тесте', '',
             'Строки матриц соответствуют разметке, столбцы — прогнозу. Precision показывает, '
             'какая доля срабатываний верна. Recall показывает, какая доля примеров класса найдена. '
             'Если модель ни разу не выбрала класс, для него принято Precision = 0.', '',
             '| Модель | Класс | Precision | Recall | F1 | Примеров |','|---|---|---:|---:|---:|---:|']
    for split, short in [('validation','val'),('test','test')]:
        for key, name in NAMES.items():
            item = data[split][key]
            f = folder/f'{key}_{short}_matrix.csv'
            with f.open(encoding='utf-8-sig', newline='') as stream:
                grid = list(csv.reader(stream))
            check(grid[0][1:] == LABELS and [r[0] for r in grid[1:]] == LABELS, f.name+' — порядок классов')
            mat = [list(map(int, row[1:])) for row in grid[1:]]
            check(mat == item['confusion_matrix'], f.name+' расходится с comparison.json')
            result = metrics(mat)
            check([r[-1] for r in result] == [30547,4619,819], f.name+' — неверные размеры классов')
            summary = dict(accuracy=sum(mat[i][i] for i in range(3))/35985,
                           macro_f1=sum(r[3] for r in result)/3,
                           weighted_f1=sum(r[3]*r[4] for r in result)/35985,
                           toxic_recall=result[-1][2])
            for metric, value in summary.items():
                check(math.isclose(item[metric],value,abs_tol=1e-8), f.name+' — неверная метрика '+metric)
            for label, p, r, f1, count in result:
                writer.writerow([split, name, label, f'{p:.8f}', f'{r:.8f}', f'{f1:.8f}', count])
                if split=='test':
                    lines.append(f'| {name} | {label} | {p:.4f} | {r:.4f} | {f1:.4f} | {count} |')
    lines += ['', 'Linear SVM с калибровкой участвовал в первом эксперименте MLflow. '
              'В этом сравнении классические модели представлены двумя компонентами ансамбля и самим '
              'ансамблем. С ними сравниваем TextCNN и RuBERT. Для Linear SVM в этом запуске '
              'нет полного набора метрик, поэтому результаты разных экспериментов не объединяем.']
    table = '\n'.join(lines)
    generated = {'reports/deep/full/per_class.csv':out.getvalue(), 'reports/deep/full/per_class.md':table+'\n'}
    for path in ('README.md','docs/NLP_FINAL_REPORT_RU.md'):
        prefix = '../' if path.startswith('docs/') else ''
        docs = '' if prefix else 'docs/'
        original = (root/path).read_text(encoding='utf-8')
        original = original.replace('**В API остаётся Logistic Regression.**',
            '**В демонстрационном режиме бота используется RuBERT-tiny2. '
            'Обычный Docker Compose сохраняет Logistic Regression.**')
        original = original.replace('Переход на RuBERT отложен до дополнительной проверки на независимых разговорных данных.',
            'Перед заменой модели в основном сервисе нужна проверка на независимых разговорных данных.')
        start, end = '<!-- nlp-class-detail -->', '<!-- /nlp-class-detail -->'
        check(original.count(start) == original.count(end) <= 1, 'Неверные границы таблицы в '+path)
        block = (start+'\n'+table+'\n\n[Валидация и тест в CSV]('+prefix+'reports/deep/full/per_class.csv) '
                 'и [запуск бота с RuBERT]('+docs+'RUBERT_DEMO_RU.md).\n'+end)
        if start in original:
            left, tail = original.split(start)
            original = left+block+tail.split(end)[1]
        else:
            original = original.rstrip()+'\n\n'+block+'\n'
        generated[path] = original
    return generated


def metadata(root):
    folder = root/'reports/deep/full'
    data, report = read(folder/'comparison.json'), read(folder/'bert.json')
    params = report['parameters']
    check(data['selected']=='bert' and report['spec']==data['spec'] and
          params['model']=='cointegrated/rubert-tiny2' and params['frozen_layers']==0 and
          report['best_epoch']==max(report['history'], key=lambda x:x['val_macro_f1'])['epoch']
          and report['validation']==data['validation']['bert'], 'Проверьте bert.json и comparison.json.')
    directory = root/'data/team12_runs/full/bert'
    config = read(directory/'config.json')
    check(config['id2label']=={str(i):c for i,c in enumerate(LABELS)},'Неверные метки config.json')
    weights = digest(directory/'model.safetensors')
    records = [read(p) for p in folder.glob('api_check_*.json')]
    check(any(r.get('weights_sha256')==weights and r.get('revision')==params['revision']
              and r.get('best_epoch')==report['best_epoch'] for r in records),
          'Не совпал SHA-256 весов с предыдущей проверкой API. Не подключаем другие веса.')
    files = {f.name:digest(f) for f in sorted(directory.iterdir()) if f.is_file() and
             f.suffix in ('.json','.txt','.model') and not f.name.startswith('.')}
    check('tokenizer_config.json' in files and ('tokenizer.json' in files or 'vocab.txt' in files),
          'Нет токенизатора RuBERT')
    scores = data['test']['bert']
    result = dict(model='RuBERT-tiny2', classes=LABELS, weights_sha256=weights,
                  tokenizer_files=files, revision=params['revision'], max_len=params['max_len'],
                  train_rows=data['spec']['sizes'][0], split_sha256=data['spec']['split_sha256'],
                  best_epoch=report['best_epoch'], test_macro_f1=scores['macro_f1'],
                  test_toxic_recall=scores['toxic_recall'], val_macro_f1=report['validation']['macro_f1'])
    return json.dumps(result, indent=2, ensure_ascii=False)+'\n'


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh-metadata',action='store_true')
    args = parser.parse_args()
    files = build(ROOT)
    if args.refresh_metadata:
        files['artifacts/rubert_metadata.json'] = metadata(ROOT)
    for name, value in files.items():
        (ROOT/name).write_text(value,encoding='utf-8')
    print('Проверено 10 матриц. Сохранено 30 строк метрик.')
