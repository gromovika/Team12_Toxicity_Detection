"""Separate opt-in Telegram polling adapter to local FastAPI /predict and /voice."""
import asyncio, logging, os, json, urllib.request
import httpx
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from .remote import send_audio

LABELS={'neutral':'нейтральное','offensive':'оскорбительное','toxic':'токсичное'}

def classify(text,url):
    if not text.strip(): raise ValueError('Empty transcription')
    u=urlparse(url)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost','::1') or u.username or u.password or u.path not in ('','/') or u.query or u.fragment: raise ValueError('Use local API URL only')
    req=urllib.request.Request(url.rstrip('/')+'/predict',data=json.dumps({'text':text}).encode(),headers={'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=20) as r: result=json.load(r)
    label=result['label']; confidence=float(result['probabilities'][label])
    if label not in LABELS or not 0<=confidence<=1: raise ValueError('Invalid response')
    return label,confidence

async def main():
    from aiogram import Bot, Dispatcher, F
    from aiogram.filters import CommandStart, Command
    from aiogram.types import Message
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1]/'.env',override=False)
    token=os.getenv('VOICE_BOT_TOKEN')
    if not token: raise RuntimeError('Set VOICE_BOT_TOKEN in local .env (different bot or stop the original polling first)')
    allowed={int(x.strip()) for x in os.environ.get('VOICE_ALLOWED_USER_IDS','').split(',') if x.strip()}
    if not allowed: raise RuntimeError('Set VOICE_ALLOWED_USER_IDS to consenting testers’ numeric IDs')
    url=os.environ.get('VOICE_API_URL','http://127.0.0.1:8000')
    bot=Bot(token=token); dp=Dispatcher(); lock=asyncio.Lock()
    def authorized(m): return m.chat.type=='private' and m.from_user is not None and m.from_user.id in allowed
    @dp.message(CommandStart())
    @dp.message(Command('help'))
    async def help_msg(m:Message):
        if authorized(m): await m.answer('Учебный сервис. Отправьте текст или голосовое до 60 секунд. Аудио или текст передаются локальному API. Текст и расшифровка могут сохраняться в БД. Не отправляйте личные данные. Прогноз не является основанием для блокировки.')
    @dp.message(F.voice)
    async def voice(m:Message):
        if not authorized(m): return
        if m.voice.duration>60 or (m.voice.file_size or 0)>10*1024*1024:
            await m.answer('Нужна запись до 60 секунд и 10 МБ.'); return
        if lock.locked(): await m.answer('Обрабатывается другая запись. Повторите запрос позже.'); return
        async with lock:
            try:
                with TemporaryDirectory() as tmp:
                    p=Path(tmp)/'message.ogg'; await bot.download(m.voice,destination=p,timeout=30)
                    result = await asyncio.to_thread(send_audio,p,url)
                text,label = result['transcript'],result['label']
                confidence = float(result['probabilities'][label])
                await m.answer(f'Распознанный текст: {text[:3000]}\nКласс: {LABELS[label]}\nУверенность классификатора: {confidence:.1%}. Результат требует проверки при сомнениях.')
            except httpx.HTTPStatusError as exc:
                detail = {413:'Файл больше 10 МБ.',415:'Нужен OGG или WAV.',422:'Проверьте, что слышна речь и запись не длиннее 60 секунд.',429:'Сервис занят, повторите позже.'}
                await m.answer(detail.get(exc.response.status_code,'Сервис распознавания недоступен.'))
            except Exception:
                await m.answer('Не удалось обработать запись. Проверьте формат и доступность сервиса.')
    @dp.message(F.text)
    async def text(m:Message):
        if not authorized(m): return
        try:
            label,p=await asyncio.to_thread(classify,m.text,url)
            await m.answer(f'Класс: {LABELS[label]}\nУверенность: {p:.1%}.')
        except Exception: await m.answer('Не удалось классифицировать сообщение.')
    try: await dp.start_polling(bot,allowed_updates=dp.resolve_used_update_types(),handle_as_tasks=False)
    finally: await bot.session.close()

if __name__=='__main__':
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(main())
