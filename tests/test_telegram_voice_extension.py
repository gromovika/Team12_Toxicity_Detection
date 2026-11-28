import json, wave, shutil
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest
from telegram_voice.audio import wer_counts,decode
from telegram_voice.bot import classify

def test_wer():
    assert wer_counts('Привет, ёж!','привет еж')==(0,2)
    assert wer_counts('я приду завтра','я приду')==(1,3)
    assert wer_counts('привет','')==(1,1)
    with pytest.raises(ValueError): wer_counts('','')

def test_decode(tmp_path):
    if not shutil.which('ffmpeg'): pytest.skip('ffmpeg unavailable')
    p=tmp_path/'x.wav'
    with wave.open(str(p),'wb') as f: f.setparams((1,2,8000,0,'NONE','')); f.writeframes(b'\0\0'*8000)
    assert decode(p,tmp_path/'converted.wav')==1
    with wave.open(str(tmp_path/'converted.wav'),'rb') as f: assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2)

def test_local_contract():
    with pytest.raises(ValueError): classify('hello','https://example.com')
    with pytest.raises(ValueError): classify('','http://127.0.0.1:8000')
    with patch('urllib.request.urlopen') as call:
        call.return_value.__enter__.return_value=__import__('io').BytesIO(b'{"label":"neutral","probabilities":{"neutral":0.9}}')
        assert classify('hello','http://127.0.0.1:8000')==('neutral',.9)
        req=call.call_args.args[0]; assert req.full_url=='http://127.0.0.1:8000/predict'; assert json.loads(req.data)=={'text':'hello'}
