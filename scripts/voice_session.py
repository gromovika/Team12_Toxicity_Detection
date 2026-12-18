"""Private, opt-in voice examples for the demo only. Never register in normal deployments."""
import asyncio
import hashlib
import io
import json
from pathlib import Path
import secrets
import shutil
import tempfile
import wave
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse
import httpx

PROMPTS = [
    ('neutral','Давай обсудим расписание после обеда.'),
    ('neutral','Пожалуйста, пришли мне список книг.'),
    ('offensive','Какой же ты невоспитанный хам.'),
    ('offensive','Ты несёшь полную чушь, глупец.'),
    ('toxic','Если снова так сделаешь, я тебя побью.'),
    ('toxic','Ещё одно слово, и я тебе врежу.'),
]


def validate(raw):
    try:
        with wave.open(io.BytesIO(raw),'rb') as w:
            n = w.getnframes()
            if (w.getframerate(),w.getnchannels(),w.getsampwidth()) != (16000,1,2) or not 16000<=n<=320000:
                raise ValueError()
            if len(w.readframes(n))!=n*2:
                raise ValueError()
    except (wave.Error,EOFError,ValueError):
        raise HTTPException(422,'Запишите от 1 до 20 секунд речи.')


def attach(app, service, root):
    key = '/record/'+secrets.token_urlsafe(24)
    parent=root/'data/voice_sessions'
    parent.mkdir(exist_ok=True,parents=True)
    folder=Path(tempfile.mkdtemp(prefix='take_',dir=parent))
    print('Личные записи будут в',folder.relative_to(root),flush=True)
    html=(Path(__file__).with_name('voice_session.html').read_text(encoding='utf-8')
          .replace('__PROMPTS__',json.dumps(PROMPTS,ensure_ascii=False)))
    lock=asyncio.Lock()

    def authorize(request):
        host = '127.0.0.1:'+str(request.scope['server'][1])
        if request.headers.get('host')!=host or (request.method=='POST' and
            request.headers.get('origin')!='http://'+host):
            raise HTTPException(403,'Только локальная страница записи')

    @app.get(key, include_in_schema=False)
    async def recorder(request:Request):
        authorize(request)
        return HTMLResponse(html, headers={'Cache-Control':'no-store','X-Frame-Options':'DENY',
                            'Referrer-Policy':'same-origin','Permissions-Policy':'microphone=(self)',
                            'Content-Security-Policy':"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src blob:; connect-src 'self'; frame-ancestors 'none'"})

    @app.post(key+'/{idx}',include_in_schema=False)
    async def submit(idx:int, request:Request):
        authorize(request)
        if not 1<=idx<=len(PROMPTS) or request.headers.get('content-type')!='audio/wav':
            raise HTTPException(400,'Проверьте номер и формат записи')
        size=request.headers.get('content-length','')
        if not size.isdecimal() or int(size)>650000:
            raise HTTPException(413,'Нужно до 20 секунд')
        raw=await request.body()
        validate(raw)
        expected,reference=PROMPTS[idx-1]
        name=f'voice_{idx:02d}.wav'
        async with lock:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://local',
                                         trust_env=False) as c:
                voice=await c.post('/voice',files={'file':(name,raw,'audio/wav')})
                if voice.status_code!=200:
                    raise HTTPException(voice.status_code,'Сервер не разобрал запись. Проверьте звук и повторите.')
                v=voice.json()
                text=await c.post('/predict',json={'text':v['transcript']})
                t=text.raise_for_status().json()
                if (t['model']!=service.metadata['model'] or t['probabilities']!=v['probabilities']
                        or t['label']!=v['label']):
                    raise HTTPException(500,'Не совпали ответы /voice и /predict')
            row=dict(file=name,source='human speech (self-reported)',expected=expected,reference=reference,
                     sha256=hashlib.sha256(raw).hexdigest(),asr='vosk-model-small-ru-0.22',
                     model=t['model'],model_version=service.version,**v,
                     confidence=v['probabilities'][v['label']],correct=expected==v['label'])
            (folder/name).write_bytes(raw)
            (folder/Path(name).with_suffix('.json')).write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            return {'transcript':row['transcript'],'label':row['label'],'expected':expected,
                    'confidence':row['confidence'],'folder':folder.name}
    return key


def export(root,session):
    if not session.startswith('take_') or not all(c.isalnum() or c=='_' for c in session):
        raise ValueError('Укажите только имя папки take_…')
    source=root/'data/voice_sessions'/session
    target=root/'reports/telegram/live_examples'
    if target.exists():
        raise FileExistsError('Папка live_examples уже есть. Существующие записи сохранены.')
    rows=[]
    for i,(expected,reference) in enumerate(PROMPTS,1):
        name=f'voice_{i:02d}.wav'
        raw=(source/name).read_bytes()
        validate(raw)
        row=json.loads((source/name).with_suffix('.json').read_text(encoding='utf-8'))
        if (row['file']!=name or row['sha256']!=hashlib.sha256(raw).hexdigest() or
            row['expected']!=expected or row['reference']!=reference or row['model']!='RuBERT-tiny2'
            or row['label']!=max(row['probabilities'],key=row['probabilities'].get)
            or row['confidence']!=row['probabilities'][row['label']] or row['correct']!=(row['label']==expected)):
            raise ValueError('Не совпадают данные '+name)
        print(name,row['transcript'],row['label'])
        rows.append(row)
    if len({r['model_version'] for r in rows})!=1:
        raise ValueError('Примеры получены разными моделями')
    if input('Проверьте согласие на публикацию всех записей и текста. Чтобы скопировать в reports, введите ДА: ').strip()!='ДА':
        print('Записи остались только в data/.')
        return
    lines=['# Проверка на живой речи','',
           'Шесть постановочных реплик одного диктора. Vosk small ru 0.22 и RuBERT-tiny2. '
           'Ожидаемые классы заданы до записи. Уверенность относится к прогнозу классификатора.',
           '', '| WAV | Расшифровка Vosk | Ожидали | Прогноз | Уверенность |','|---|---|---|---|---:|']
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        bundle=Path(tmp)/'bundle'
        bundle.mkdir()
        for row in rows:
            name=row['file']
            raw=(source/name).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row['sha256']:
                raise ValueError('Файл изменился во время проверки')
            (bundle/name).write_bytes(raw)
            lines.append(f"| [{name}]({name}) | {row['transcript']} | {row['expected']} | {row['label']} | {row['confidence']:.1%} |")
        lines+=['',f"Совпало с разметкой {sum(r['correct'] for r in rows)} из 6. "
                'Эта проверка не даёт общей оценки качества на живой речи.','']
        (bundle/'samples.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        (bundle/'README.md').write_text('\n'.join(lines),encoding='utf-8')
        bundle.rename(target)
    print('Готово',target.relative_to(root), 'Git add и push не выполнялись.')


if __name__=='__main__':
    import sys
    if len(sys.argv)!=3 or sys.argv[1]!='export':
        raise SystemExit('Запись через scripts/rubert_demo.py record. Экспорт через scripts/voice_session.py export take_…')
    export(Path(__file__).resolve().parents[1],sys.argv[2])
