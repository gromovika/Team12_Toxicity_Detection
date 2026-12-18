"""Disposable Compose project. Original deployment and secrets are never used."""
import os
from pathlib import Path
import subprocess
import sys
import secrets
import json
import urllib.request
import time

root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root))
from telegram_voice.remote import send_audio
if not (root/'data/vosk-model-small-ru-0.22/am/final.mdl').is_file():
    raise SystemExit('Требуется исходная папка data/vosk-model-small-ru-0.22')
project = 'team12voice'+secrets.token_hex(4)
env = dict(os.environ,POSTGRES_PASSWORD=secrets.token_hex(16),GRAFANA_PASSWORD=secrets.token_hex(16),
           API_HOST_PORT='0',BOT_TOKEN='',VOICE_BOT_TOKEN='',PROXY_URL='',MODEL_VERSION='baseline')
def docker(*args,capture=False):
    return subprocess.run(['docker','compose','--env-file','/dev/null','-f','compose.yaml','-p',project,*args],
                          env=env,check=True,text=True,stdout=subprocess.PIPE if capture else None).stdout
print('Temporary Compose project',project,flush=True)
docker('config','--quiet')
try:
    docker('up','--build','-d','db','api')
    port = docker('port','api','8000',capture=True).strip().split(':')[-1]
    url = 'http://127.0.0.1:'+str(int(port))
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(60):
        try:
            with client.open(url+'/health/ready',timeout=3) as r:
                if json.load(r)['status']=='ready':
                    break
        except OSError:
            pass
        time.sleep(2)
    else:
        raise SystemExit('Тестовый API не стал готов за время ожидания')
    sample = root/'data/voice_synthetic_milena/01_clean.wav'
    result = send_audio(sample,url)
    req = urllib.request.Request(url+'/predict',data=json.dumps({'text':result['transcript']}).encode(),
                                 headers={'Content-Type':'application/json'})
    with client.open(req,timeout=10) as r:
        pred = json.load(r)
    if pred['label']!=result['label'] or pred['probabilities']!=result['probabilities']:
        raise RuntimeError('Расхождение ответов /voice и /predict')
    print('Voice and text predictions match',flush=True)
    subprocess.run([sys.executable,'-m','telegram_voice.export_examples','--url',url],check=True)
finally:
    docker('down','--volumes')
