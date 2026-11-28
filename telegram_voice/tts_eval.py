"""Generate controlled synthetic speech, then evaluate ASR and downstream classifier.
Synthetic files are not Telegram recordings and not training data.
"""
import argparse,csv,json,subprocess,shutil,sys,wave
from pathlib import Path
import numpy as np
from .audio import Recognizer, decode, wer_counts

EXAMPLES=[('neutral','Привет, встречаемся завтра в шесть часов.'),('neutral','Я отправлю документ после обеда.'),('neutral','Мне понравился этот фильм.'),('neutral','Пожалуйста, проверь расписание занятий.'),('offensive','Ты совершенно бездарный человек.'),('offensive','Какой же ты глупый и жалкий.'),('offensive','Твои ответы просто тупые.'),('offensive','Ты ничего не умеешь, неудачник.'),('toxic','Я тебя ударю, если ты ещё раз придёшь.'),('toxic','Я найду тебя и побью.'),('toxic','Я сломаю тебе руку, если ты не замолчишь.'),('toxic','Я хочу избить тебя за это.')]

def generate(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42); rows=[]
    if not shutil.which('espeak') and not shutil.which('espeak-ng'): raise RuntimeError('Install espeak or espeak-ng')
    es=shutil.which('espeak-ng') or shutil.which('espeak')
    for i,(label,ref) in enumerate(EXAMPLES,1):
        raw=out/f'{i:02d}_raw.wav'; clean=out/f'{i:02d}_clean.wav'; noisy=out/f'{i:02d}_noisy.wav'
        subprocess.run([es,'-v','ru','-s','145','-w',str(raw),ref],check=True,capture_output=True); dur=decode(raw,clean); raw.unlink()
        with wave.open(str(clean),'rb') as f: params=f.getparams(); x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(float)
        rms=np.sqrt(np.mean(x*x)); noise=rng.normal(0,1,len(x)); noise*=rms/(10**(10/20)*np.sqrt(np.mean(noise*noise)))
        with wave.open(str(noisy),'wb') as f: f.setparams(params); f.writeframes(np.clip(np.rint(x+noise),-32768,32767).astype('<i2').tobytes())
        for p,condition in ((clean,'clean'),(noisy,'noise_10db')): rows.append({'file':p.name,'label':label,'reference':ref,'condition':condition,'seconds':dur,'source':'synthetic_espeak'})
    with (out/'manifest.csv').open('w',encoding='utf-8',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(f'{len(rows)} synthetic audio files; total duration {sum(r["seconds"] for r in rows):.1f} sec.')
    return rows

def evaluate(data,model_dir,classifier,out):
    import joblib,sklearn
    from sklearn.metrics import accuracy_score
    data=Path(data); model=joblib.load(classifier); recognizer=Recognizer(model_dir); rows=[]
    with (data/'manifest.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            text,_=recognizer.transcribe(data/r['file']); errors,n=wer_counts(r['reference'],text)
            rows.append({**r,'hypothesis':text,'word_errors':errors,'reference_words':n,'pred_reference':str(model.predict([r['reference']])[0]),'pred_asr':str(model.predict([text])[0]) if text else 'unrecognized'})
    summary={}
    for condition in sorted({r['condition'] for r in rows}):
        group=[r for r in rows if r['condition']==condition]; truth=[r['label'] for r in group]
        summary[condition]={'count':len(group),'wer':sum(r['word_errors'] for r in group)/sum(r['reference_words'] for r in group),'reference_accuracy':accuracy_score(truth,[r['pred_reference'] for r in group]),'asr_accuracy':accuracy_score(truth,[r['pred_asr'] for r in group]),'unrecognized':sum(not r['hypothesis'] for r in group)}
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'source':'synthetic_espeak','sklearn_version':sklearn.__version__,'summary':summary,'samples':rows},ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','evaluate']);p.add_argument('--data',type=Path,default=Path('data/voice_synthetic'));p.add_argument('--model',type=Path,default=Path('data/vosk-model-small-ru-0.22'));p.add_argument('--classifier',type=Path,default=Path('artifacts/baseline_model.joblib'));p.add_argument('--out',type=Path,default=Path('reports/telegram/asr_synthetic.json'));a=p.parse_args()
    if a.action=='generate': generate(a.data)
    else: evaluate(a.data,a.model,a.classifier,a.out)
