"""Integration check for Team12. Run from the repository root. No live Telegram calls.
The Telegram transport is simulated. aiogram dispatch, OGG, HTTP, ASR and the model
run locally. A temporary Compose project uses its own DB and a random loopback port.
"""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path.cwd()
if not (ROOT/'telegram_voice/bot.py').is_file() or not (ROOT/'compose.yaml').is_file():
    raise SystemExit('Запустите из корня Team12_NLP_VSCode.')
sys.path[:1] = [str(ROOT)]
import httpx
from telegram_voice import bot as adapter


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def render_ogg(source, target):
    base = ['ffmpeg','-nostdin','-v','error','-y','-i',str(source),'-vn','-ac','1','-ar','48000']
    for encoder in (['-c:a','libopus'], ['-c:a','opus','-strict','-2']):
        result = subprocess.run(base+encoder+['-f','ogg',str(target)],capture_output=True,timeout=30)
        if result.returncode == 0:
            audio = target.read_bytes()
            if audio.startswith(b'OggS') and b'OpusHead' in audio[:128]:
                return audio
    raise RuntimeError('FFmpeg не смог создать OGG/Opus. '+result.stderr.decode(errors='replace')[-240:])


async def exercise(url, audio, expected_model='Logistic Regression'):
    from aiogram import Bot, Dispatcher
    from aiogram.types import Update, User

    # Synthetic test identity only. Bot.download and outgoing Bot API calls are intercepted.
    local_id = 100001
    replies, downloads, api_results = [], [], []
    original_send = adapter.send_audio

    def send_and_record(path, endpoint):
        check(endpoint == url and path.read_bytes() == audio, 'Неверный адрес или изменилось аудио')
        result = original_send(path, endpoint)
        api_results.append(result)
        return result

    async def download(self, file, destination, **kwargs):
        downloads.append(file.file_id)
        Path(destination).write_bytes(audio)

    async def intercept(self, method, *args, **kwargs):
        kind = type(method).__name__
        if kind == 'GetMe':
            return User(id=local_id,is_bot=True,first_name='Test',username='local_test_bot')
        check(kind == 'SendMessage','Неожиданный вызов Bot API '+kind)
        replies.append(method.text)
        return None

    async def fake_polling(dispatcher, bot, **kwargs):
        async def feed(i, uid=42, duration=4, size=None, text=None):
            data = {'message_id':i, 'date':int(time.time()), 'chat':{'id':uid,'type':'private'},
                    'from':{'id':uid,'is_bot':False,'first_name':'Test'}}
            if text is None:
                data['voice'] = {'file_id':'local-audio','file_unique_id':'unique-audio',
                                 'duration':duration,'file_size':len(audio) if size is None else size,
                                 'mime_type':'audio/ogg'}
            else:
                data['text'] = text
            update = Update.model_validate({'update_id':i,'message':data},context={'bot':bot})
            await dispatcher.feed_update(bot, update)

        await feed(1,uid=99)
        check(not downloads and not replies,'Обработан запрос вне списка доступа')
        await feed(2,duration=61)
        await feed(3,size=10*1024*1024+1)
        check(not downloads and len(replies)==2 and all('60 секунд' in x for x in replies),
              'Не сработали ограничения бота')
        print('Доступ, 60 секунд и 10 МБ на стороне бота OK',flush=True)
        await feed(4)
        check(len(downloads)==1 and len(api_results)==1 and len(replies)==3,
              'Нет ответа /voice. Ответ обработчика: '+str(replies[2:]))
        result=api_results[0]
        transcript=result['transcript']
        label=result['label']
        name=adapter.LABELS[label]
        confidence=f"{result['probabilities'][label]:.1%}"
        check(transcript.strip() and transcript in replies[-1] and name in replies[-1] and
              confidence in replies[-1], 'Ответ бота расходится с /voice')
        print('OGG → /voice → ответ обработчика OK',flush=True)
        print(transcript,'|',label,confidence,flush=True)
        await feed(5,text=transcript)
        check(len(replies)==4 and name in replies[-1] and confidence in replies[-1],
              'Текстовый обработчик ответил иначе')
        async with httpx.AsyncClient(trust_env=False,timeout=20) as client:
            response = await client.post(url+'/predict',json={'text':transcript})
            response.raise_for_status()
            pred=response.json()
            check(pred['label']==label and pred['probabilities']==result['probabilities'],
                  'Ответы /predict и /voice расходятся')
            check(pred['model']==expected_model,'Неверная модель API')
            # Exercise the actual multipart size check in the API, independent of the bot.
            bad=await client.post(url+'/voice',files={'file':('limit.ogg',bytes(10485761),'audio/ogg')})
            check(bad.status_code==413, f'Для файла >10 МБ сервер ответил {bad.status_code}')
        print('Текстовый обработчик, /predict и серверный лимит 10 МБ OK',flush=True)

    isolated={'VOICE_API_URL':url,'VOICE_ALLOWED_USER_IDS':'42','BOT_TOKEN':'',
              'VOICE_BOT_TOKEN':str(local_id)+':'+secrets.token_urlsafe(27),
              'NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'}
    with patch.dict(os.environ,isolated), patch('dotenv.load_dotenv',return_value=False), \
         patch.object(Dispatcher,'start_polling',fake_polling), patch.object(Bot,'download',download), \
         patch.object(Bot,'__call__',intercept), patch.object(adapter,'send_audio',send_and_record):
        await adapter.main()
    check(len(api_results)==1 and len(replies)==4,'Не все сценарии прошли')
    return api_results[0]


def run():
    for tool in ('docker','ffmpeg'):
        check(shutil.which(tool), 'В PATH нет '+tool)
    check((ROOT/'data/vosk-model-small-ru-0.22/am/final.mdl').is_file(), 'Нет локальной модели Vosk')
    folder=ROOT/'reports/telegram/audio_examples'
    sample=folder/'Milena_01.wav'
    row=next(x for x in json.loads((folder/'samples.json').read_text(encoding='utf8')) if x['file']==sample.name)
    check(row['source']=='Milena' and hashlib.sha256(sample.read_bytes()).hexdigest()==row['sha256'],
          'Не совпал контрольный WAV Milena')
    with tempfile.TemporaryDirectory() as tmp:
        audio=render_ogg(sample,Path(tmp)/'test.ogg')
    project='team12ogg'+secrets.token_hex(6)
    env=dict(os.environ,POSTGRES_PASSWORD=secrets.token_hex(16),GRAFANA_PASSWORD=secrets.token_hex(16),
             API_HOST_PORT='0',BOT_TOKEN='',VOICE_BOT_TOKEN='',PROXY_URL='',MODEL_VERSION='baseline')
    def compose(*args,capture=False):
        cmd=['docker','compose','--env-file','/dev/null','-p',project,'-f','compose.yaml',*args]
        return subprocess.run(cmd,check=True,env=env,text=True,stdout=subprocess.PIPE if capture else None).stdout
    print('Временный проект',project,flush=True)
    compose('config','--quiet')
    try:
        compose('up','--build','-d','db','api')
        port=int(compose('port','api','8000',capture=True).strip().split(':')[-1])
        url='http://127.0.0.1:'+str(port)
        with httpx.Client(timeout=3,trust_env=False) as client:
            for _ in range(60):
                try:
                    ping=client.get(url+'/health/ready')
                    if ping.status_code==200 and ping.json().get('status')=='ready':
                        break
                except httpx.TransportError:
                    pass
                time.sleep(2)
            else:
                raise RuntimeError('Тестовый API не стал готов за 120 секунд')
        result=asyncio.run(exercise(url,audio))
    finally:
        compose('down','--volumes')
    report={'scope':'Offline Telegram transport simulation, real local Docker API, OGG/Opus, Vosk, PostgreSQL',
            'model':'Logistic Regression','source':'Milena_01.wav','wav_sha256':row['sha256'],
            'ogg_sha256':hashlib.sha256(audio).hexdigest(),'voice':result,'predict_match':True,
            'bot_allowlist_checked':True,'bot_limits_checked':True,'api_size_limit_checked':True,
            'live_telegram':False}
    dest=ROOT/'reports/telegram'/('ogg_check_'+project+'.json')
    with dest.open('x',encoding='utf8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
        f.write('\n')
    print('Отчёт',dest.relative_to(ROOT))
    print('OGG BOT CHECK OK')


if __name__=='__main__':
    run()
