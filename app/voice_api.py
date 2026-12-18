"""Server-side single-file voice endpoint. No Telegram token is required."""
import os
import subprocess
import threading
import wave
from functools import lru_cache
from tempfile import TemporaryDirectory
from pathlib import Path
from fastapi import HTTPException, UploadFile, File
from pydantic import ValidationError
from voice_audio import MAX_BYTES, MAX_SECONDS, Recognizer

DEFAULT_MODEL = Path(__file__).resolve().parents[1]/'data/vosk-model-small-ru-0.22'
LOCK = threading.Lock()

@lru_cache(maxsize=1)
def recognizer():
    return Recognizer(os.environ.get('VOSK_MODEL_PATH', str(DEFAULT_MODEL)))

def register_voice(app,classify):
    @app.middleware('http')
    async def limit_request(request,call_next):
        if request.url.path.rstrip('/') == '/voice' and request.method=='POST':
            from fastapi.responses import JSONResponse
            length = request.headers.get('content-length','')
            if not length.isdecimal():
                return JSONResponse({'detail':'Нужен Content-Length'},status_code=411)
            if int(length)>MAX_BYTES+65536:
                return JSONResponse({'detail':'Слишком большой запрос'},status_code=413)
        return await call_next(request)

    @app.post('/voice')
    def voice(file: UploadFile = File(...)):
        suffix = Path(file.filename or '').suffix.lower()
        if suffix not in ('.wav','.ogg'):
            raise HTTPException(415,'Поддерживаются WAV и OGG')
        raw = file.file.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            raise HTTPException(413,'Аудио превышает 10 МБ')
        if not raw:
            raise HTTPException(422,'Пустой файл')
        signature = raw[:4]==b'OggS' if suffix=='.ogg' else raw[:4]==b'RIFF' and raw[8:12]==b'WAVE'
        if not signature:
            raise HTTPException(415,'Содержимое не соответствует формату файла')
        if not LOCK.acquire(blocking=False):
            raise HTTPException(429,'Сервер уже распознаёт запись')
        try:
            with TemporaryDirectory() as tmp:
                source = Path(tmp)/('voice'+suffix)
                source.write_bytes(raw)
                try:
                    text,duration = recognizer().transcribe(source)
                except (ImportError,FileNotFoundError,RuntimeError) as exc:
                    raise HTTPException(503,'Проверьте Vosk, модель и FFmpeg') from exc
                except (subprocess.SubprocessError,ValueError,wave.Error,EOFError) as exc:
                    raise HTTPException(422,'Некорректное аудио или длительность свыше 60 секунд') from exc
        finally:
            LOCK.release()
        if not 0 < duration <= MAX_SECONDS or not text.strip():
            raise HTTPException(422,'Нужна запись с речью до 60 секунд')
        try:
            prediction = classify(text)
        except ValidationError as exc:
            raise HTTPException(422,'Не удалось классифицировать расшифровку') from exc
        return {'transcript':text,'label':prediction.label,'probabilities':prediction.probabilities}
