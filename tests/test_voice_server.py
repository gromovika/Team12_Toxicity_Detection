import io
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import voice_api

@pytest.fixture
def wav():
    buf = io.BytesIO()
    with wave.open(buf,'wb') as f:
        f.setparams((1,2,16000,0,'NONE',''))
        f.writeframes(bytes(3200))
    return buf.getvalue()

@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    voice_api.register_voice(app,lambda text: SimpleNamespace(label='neutral',probabilities={'neutral':.8,'offensive':.15,'toxic':.05}))
    monkeypatch.setattr(voice_api,'recognizer',lambda:SimpleNamespace(transcribe=lambda p:('привет',.1)))
    return TestClient(app)

def test_voice_ok(client,wav):
    r = client.post('/voice',files={'file':('x.wav',wav)})
    assert r.status_code==200
    assert r.json()==dict(transcript='привет',label='neutral',probabilities={'neutral':.8,'offensive':.15,'toxic':.05})

def test_limits(client,wav,monkeypatch):
    for name,raw,status in [('x.wav',b'',422),('x.mp3',wav,415),('x.ogg',wav,415),('x.wav',wav+bytes(10485760),413)]:
        assert client.post('/voice',files={'file':(name,raw)}).status_code==status
    for result in [('',.1),('текст',61)]:
        monkeypatch.setattr(voice_api,'recognizer',lambda:SimpleNamespace(transcribe=lambda p:result))
        assert client.post('/voice',files={'file':('x.wav',wav)}).status_code==422
