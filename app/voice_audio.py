"""Decode a voice message to 16 kHz mono PCM and recognize Russian speech."""
import json, re, subprocess, wave
from pathlib import Path
from tempfile import TemporaryDirectory

MAX_SECONDS = 60
MAX_BYTES = 10 * 1024 * 1024

def decode(source, target):
    source, target = Path(source), Path(target)
    if not source.is_file() or not 0 < source.stat().st_size <= MAX_BYTES:
        raise ValueError('Audio file is empty, absent or too large')
    # Decode one extra second to reject files that exceed the limit, not silently truncate.
    subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-protocol_whitelist','file','-f',{'.ogg':'ogg','.aiff':'aiff','.wav':'wav'}[source.suffix.lower()],'-i',str(source),'-vn','-t',str(MAX_SECONDS+1),'-ac','1','-ar','16000','-c:a','pcm_s16le',str(target)],check=True,timeout=90,capture_output=True)
    with wave.open(str(target),'rb') as w:
        duration=w.getnframes()/w.getframerate()
        if not 0 < duration <= MAX_SECONDS: raise ValueError('Audio duration must be 0–60 seconds')
    return duration

class Recognizer:
    def __init__(self, model_path):
        from vosk import Model, SetLogLevel
        model_path=Path(model_path)
        if not model_path.is_dir(): raise FileNotFoundError('Download the Russian Vosk model first')
        SetLogLevel(-1)
        self.model=Model(str(model_path))

    def transcribe(self, source):
        from vosk import KaldiRecognizer
        with TemporaryDirectory() as tmp:
            target=Path(tmp)/'audio.wav'
            duration=decode(source,target)
            rec=KaldiRecognizer(self.model,16000)
            parts=[]
            with wave.open(str(target),'rb') as w:
                while chunk:=w.readframes(4000):
                    if rec.AcceptWaveform(chunk): parts.append(json.loads(rec.Result()).get('text',''))
            parts.append(json.loads(rec.FinalResult()).get('text',''))
            text=' '.join(' '.join(parts).split())
            return text,duration

def tokens(text):
    return re.findall(r'[а-яa-z0-9]+',text.lower().replace('ё','е'))

def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1): nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]

def wer_counts(reference,hypothesis):
    a,b=tokens(reference),tokens(hypothesis)
    if not a: raise ValueError('Reference must contain words')
    return edit_distance(a,b),len(a)
