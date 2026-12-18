"""Run sequentially in the VS Code terminal with the dedicated interpreter."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
import platform

root = Path(__file__).resolve().parents[1]
os.chdir(root)
p = argparse.ArgumentParser()
p.add_argument('stage',choices=['smoke','full','cnn','bert','compare'])
p.add_argument('--vectors',type=Path)
p.add_argument('--device',default='auto',choices=['auto','cpu','mps'])
p.add_argument('--batch',type=int)
a = p.parse_args()
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')

def run(*args):
    print('Running',*args,flush=True)
    subprocess.run([sys.executable,'-m',*args],check=True)
if a.stage=='smoke':
    if sys.version_info[:2]!=(3,12):
        raise SystemExit('Откройте терминал с Python 3.12.')
    run('pip','install','-r','requirements-deep.txt')
    run('pip','check')
    run('pytest','-q','tests/test_deep_metrics.py','tests/test_voice_server.py')
import torch
print(platform.machine(),platform.python_version(),'torch',torch.__version__,'MPS',torch.backends.mps.is_available(),flush=True)
flags = ['--smoke'] if a.stage=='smoke' else []
opts = ['--device',a.device]
if a.batch:
    opts += ['--batch',str(a.batch)]
if a.stage in ['smoke','full']:
    run('nlp_extension.classical',*flags)
if a.stage in ['smoke','full','cnn']:
    run('nlp_extension.deep_model',*opts,*flags,*(['--vectors',str(a.vectors)] if a.vectors else []))
if a.stage in ['smoke','full','bert']:
    run('nlp_extension.transformer_model',*opts,*flags)
if a.stage in ['smoke','full','compare']:
    run('nlp_extension.compare_all','--device',a.device,*flags,*([] if flags else ['--update-docs']))
    print('SMOKE OK' if flags else 'FULL COMPARISON OK',flush=True)
