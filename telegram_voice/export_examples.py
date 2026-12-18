"""Publish only the named TTS fixtures. Extra recordings require an explicit choice."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from telegram_voice.remote import send_audio

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url',required=True)
    parser.add_argument('--consented',nargs='+',type=Path,help='Only recordings approved for sharing')
    args = parser.parse_args()
    folder = Path('reports/telegram/audio_examples')
    folder.mkdir(parents=True,exist_ok=True)
    inputs = [(Path('data/voice_synthetic_milena')/f'{i:02d}_clean.wav','Milena') for i in [1,5,9]]
    inputs.extend((p,'recording') for p in (args.consented or []))
    rows = []
    for i,(path,source) in enumerate(inputs,1):
        response = send_audio(path,args.url)
        label = response['label']
        file = f'{source}_{i:02d}'+path.suffix.lower()
        shutil.copyfile(path,folder/file)
        rows.append(dict(file=file,source=source,sha256=sha256(path.read_bytes()).hexdigest(),
                         confidence=response['probabilities'][label],**response))
    (folder/'samples.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    md = ['## Проверка голоса через POST /voice','',
          'Milena — синтезированная речь. Значение уверенности относится к классификатору текста.',
          '','| Файл | Транскрипция Vosk | Прогноз | Уверенность |','|---|---|---|---:|']
    for r in rows:
        md.append('| {file} | {transcript} | {label} | {confidence:.1%} |'.format(**r))
    block = '\n'.join(md)
    (folder/'README.md').write_text(block+'\n',encoding='utf8')
    start,end = '<!-- team12-audio -->','<!-- /team12-audio -->'
    doc = Path('docs/NLP_FINAL_REPORT_RU.md')
    old = doc.read_text(encoding='utf8')
    prefix,_,tail = old.partition(start)
    if tail and end not in tail:
        raise ValueError('Проверьте границы раздела team12-audio')
    doc.write_text(prefix.rstrip()+'\n\n'+start+'\n'+block+'\n'+end+(tail.partition(end)[2] or '\n'),encoding='utf8')
    print(block)

if __name__=='__main__':
    main()
