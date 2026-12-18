"""Run existing tests in a separate process with disposable PostgreSQL."""
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
pw = secrets.token_hex(16)
env = dict(os.environ,POSTGRES_PASSWORD=pw,BOT_TOKEN='',VOICE_BOT_TOKEN='',DB_URL='')
def docker(*args):
    return subprocess.check_output(['docker',*args],env=env,text=True).strip()
cid = docker('run','--rm','-d','-e','POSTGRES_PASSWORD','-e','POSTGRES_DB=toxicity_test',
             '-p','127.0.0.1::5432','postgres:17-alpine')
try:
    for _ in range(50):
        if subprocess.run(['docker','exec',cid,'pg_isready','-h','127.0.0.1','-U','postgres','-d','toxicity_test'],
                          stdout=subprocess.DEVNULL).returncode==0:
            break
        time.sleep(1)
    else:
        raise SystemExit('Тестовая PostgreSQL не отвечает')
    port = int(docker('port',cid,'5432/tcp').split(':')[-1])
    env['TEAM12_TEST_DB_URL']=f'postgresql://postgres:{pw}@127.0.0.1:{port}/toxicity_test'
    env['PYTHONPATH']=str(Path('app').resolve())
    subprocess.run([sys.executable,'-m','pytest','-q','tests','app/tests','nlp_extension/test_experiment.py'],env=env,check=True)
finally:
    docker('rm','-f',cid)
