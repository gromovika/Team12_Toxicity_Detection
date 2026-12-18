"""Run the actual FastAPI app against an isolated, temporary PostgreSQL."""
import argparse
import asyncio
import contextlib
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser

import httpx
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'app'), str(ROOT/'scripts'), str(ROOT)]
from class_report import check, digest, LABELS, read


@contextlib.contextmanager
def local_db():
    password = secrets.token_hex(24)
    def docker(*args):
        return subprocess.check_output(['docker', *args], text=True, timeout=100,
                                       env=dict(os.environ, POSTGRES_PASSWORD=password)).strip()
    cid = docker('run', '-d', '--rm', '-e', 'POSTGRES_PASSWORD', '-e', 'POSTGRES_DB=toxicity_test',
                 '-p','127.0.0.1::5432', '--tmpfs','/var/lib/postgresql/data',
                 'postgres:17-alpine')
    try:
        for _ in range(60):
            status = subprocess.run(['docker','exec',cid,'pg_isready','-h','127.0.0.1',
                                     '-U','postgres','-d','toxicity_test'],capture_output=True,timeout=10)
            if status.returncode==0:
                break
            time.sleep(1)
        else:
            raise RuntimeError('Не запустилась временная база PostgreSQL')
        port = int(docker('port',cid,'5432/tcp').rsplit(':',1)[1])
        yield f'postgresql+psycopg2://postgres:{password}@127.0.0.1:{port}/toxicity_test'
    finally:
        docker('rm','-f',cid)


@contextlib.contextmanager
def server(app):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        url = 'http://127.0.0.1:'+str(sock.getsockname()[1])
        config = uvicorn.Config(app, log_level='warning', access_log=False, lifespan='on', loop='asyncio')
        api = uvicorn.Server(config)
        thread = threading.Thread(target=api.run, kwargs={'sockets':[sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(1200):
                if api.started:
                    break
                check(thread.is_alive(), 'Ошибка запуска API. Смотрите сообщения выше.')
                time.sleep(.1)
            else:
                raise RuntimeError('Запуск API занял более 120 с')
            yield url
        finally:
            api.should_exit = True
            thread.join(15)


def prove(main, url):
    from check_telegram_ogg import exercise, render_ogg
    sample = ROOT/'reports/telegram/audio_examples/Milena_01.wav'
    row = next(r for r in read(sample.parent/'samples.json') if r['file']==sample.name)
    check(row['sha256']==digest(sample),'Изменился тестовый WAV')
    with httpx.Client(base_url=url,trust_env=False,timeout=120) as client:
        status = client.get('/health/ready').raise_for_status().json()
        info = client.get('/model-info').raise_for_status().json()
        check(status['model_version']==main.service.version and info['model']=='RuBERT-tiny2'
              and info['classes']==LABELS and info['metadata_loaded'],'API загрузил другую модель')
        result = client.post('/voice',files={'file':('sample.wav',sample.read_bytes(),'audio/wav')}).raise_for_status().json()
        pred = client.post('/predict',json={'text':result['transcript']}).raise_for_status().json()
        check(pred['model']==info['model'] and pred['label']==result['label']
              and pred['probabilities']==result['probabilities'], 'Различаются /voice и /predict')
        check(client.post('/predict',json={'text':'   '}).status_code==422,'Пустой текст принят')
        print('RuBERT /health/ready, /model-info, WAV и /predict OK', flush=True)
    with tempfile.TemporaryDirectory() as t:
        ogg = render_ogg(sample,Path(t)/'sample.ogg')
        bot_result = asyncio.run(exercise(url,ogg,expected_model=info['model']))
    versions = main.db.model_versions()
    check(len(versions)==1 and versions[0].version==main.service.version
          and versions[0].model_name==info['model'],'Ошибка регистрации версии в БД')
    rows = main.db.recent_predictions()
    check(len(rows)>=4 and all(r.model_version_id==versions[0].id for r in rows),
          'Не подтверждена запись результатов в PostgreSQL')
    path=ROOT/'reports/deep/full/rubert_demo_check.json'
    report=dict(scope='Local FastAPI, temporary PostgreSQL, Vosk, simulated Telegram transport',
                model_info=info, version=main.service.version, live_telegram=False,
                weights_sha256=main.service.metadata['weights_sha256'], source=sample.name,
                sample_sha256=row['sha256'], wav=result, ogg=bot_result, predict_match=True,
                database_version_verified=True)
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('RUBERT DEMO OK. Проверены обработчики бота и запись в тестовую БД. Telegram имитирован.',flush=True)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','serve','record'],nargs='?',default='check')
    action = parser.parse_args().action
    os.chdir(ROOT)
    for exe in ['docker','ffmpeg']:
        check(shutil.which(exe), 'Не найден '+exe)
    vosk = ROOT/'data/vosk-model-small-ru-0.22'
    check((vosk/'am/final.mdl').is_file(), 'Нет модели Vosk')
    os.environ.update(BOT_TOKEN='', VOICE_BOT_TOKEN='', PROXY_URL='', MODEL_BACKEND='rubert',
                      PYTHON_DOTENV_DISABLED='1', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      RUBERT_DIR=str(ROOT/'data/team12_runs/full/bert'),
                      RUBERT_METADATA=str(ROOT/'artifacts/rubert_metadata.json'),
                      VOSK_MODEL_PATH=str(vosk), MAX_TEXT_LENGTH='4096')
    print('Запуск отдельного API RuBERT и временной PostgreSQL. Первый запуск занимает некоторое время.',flush=True)
    with local_db() as db_url:
        os.environ['DB_URL'] = db_url
        import main
        if action=='record':
            from voice_session import attach
            page = attach(main.app, main.service, ROOT)
        with server(main.app) as url:
            if action=='check':
                prove(main,url)
                return
            with httpx.Client(trust_env=False) as client:
                info=client.get(url+'/model-info',timeout=10).raise_for_status().json()
                check(info['model']=='RuBERT-tiny2','Неверная модель')
            if action=='record':
                print('Страница записи только на этом компьютере:',url+page,flush=True)
                webbrowser.open(url+page)
            else:
                print('RuBERT API:',url+'/docs',flush=True)
                print('Для отдельного тестового бота во втором терминале из корня проекта:',flush=True)
                print(f'VOICE_API_URL={url} .venv-nlp/bin/python -m telegram_voice.bot',flush=True)
            print('Остановка демо и удаление его временной БД — Ctrl+C.',flush=True)
            while True:
                time.sleep(1)


if __name__=='__main__':
    try:
        run()
    except KeyboardInterrupt:
        print('Демо остановлено.')
