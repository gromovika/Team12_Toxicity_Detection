"""Recheck six saved Vosk transcripts and compare them with the prompts, offline."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

ROOT = Path.cwd().resolve()
LIVE = Path("reports/telegram/live_examples")
SCRIPT = Path("scripts/finalize_live_voice.py")
START, END = "<!-- team12-live-audit -->", "<!-- /team12-live-audit -->"
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
sys.path[:0] = [str(ROOT/"app"), str(ROOT/"scripts")]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(n):
    return f"{100*n:.1f}".replace(".", ",") + "%"


def add_section(doc, content):
    text = doc.read_text(encoding="utf-8")
    require(text.count(START) == text.count(END) <= 1, f"Нарушена разметка {doc}")
    section = START + "\n" + content.strip() + "\n" + END
    if START not in text:
        return text.rstrip() + "\n\n" + section + "\n"
    left, right = text.split(START)
    require(END in right, f"Проверьте границы раздела {doc}")
    return left + section + right.split(END)[1]


def analyze(model, rows):
    from voice_audio import wer_counts, tokens
    from nlp_backend import CLASSES, digest
    from voice_session import PROMPTS
    require(len(rows) == len(PROMPTS) == 6, "Нужны шесть записей.")
    results = []
    for i, (row, (expected, reference)) in enumerate(zip(rows, PROMPTS), 1):
        name = f"voice_{i:02d}.wav"
        path = LIVE / name
        require(row["file"] == name and not path.is_symlink() and digest(path) == row["sha256"],
                "Проверьте имя и SHA-256 файла " + name)
        with wave.open(str(path), "rb") as wav:
            require((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
                    and 16000 <= wav.getnframes() <= 320000, "Неверный WAV " + name)
        require(row["expected"] == expected and row["reference"] == reference and
                row["model_version"] == model.version and row["model"] == "RuBERT-tiny2"
                and row["asr"] == "vosk-model-small-ru-0.22", "Расходятся метаданные " + name)
        text = row["transcript"]
        require(text.strip() and not any(ch in text for ch in "\n\r|<>"), "Проверьте текст " + name)
        normalized = " ".join(tokens(reference))
        pred = {k: model.predict(v) for k, v in
                [("original", reference), ("words", normalized), ("vosk", text)]}
        scores = row["probabilities"]
        require(set(scores) == set(CLASSES) and row["label"] == pred["vosk"]["label"]
                and row["correct"] == (row["label"] == expected)
                and math.isclose(row["confidence"], scores[row["label"]], abs_tol=1e-6)
                and all(math.isclose(scores[k], pred["vosk"]["probabilities"][k], abs_tol=1e-4)
                        for k in CLASSES), "Повторный прогноз расходится с samples.json для " + name)
        errors, count = wer_counts(reference, text)
        results.append(dict(file=name, expected=expected, reference=reference, words=normalized,
                            transcript=text, edits=errors, word_count=count, predictions=pred,
                            confidence=row["confidence"], correct=row["correct"]))
    return results


def render(results, version):
    from nlp_backend import CLASSES
    def label(r, k):
        return r["predictions"][k]["label"]
    def correct(k):
        return sum(label(r, k) == r["expected"] for r in results)
    def rate(c):
        return sum(r["correct"] for r in results if r["expected"] == c)
    count = correct("vosk")
    edits = sum(r["edits"] for r in results)
    words = sum(r["word_count"] for r in results)
    exact = sum(r["edits"] == 0 for r in results)
    missed = [r for r in results if r["expected"] != "neutral" and label(r,"vosk") == "neutral"]
    changed = sum(label(r,"words") != label(r,"vosk") for r in results)
    summary = (f"Один диктор прочитал шесть заданных фраз, по две на класс. "
               f"После распознавания Vosk small ru 0.22 модель RuBERT-tiny2 верно определила "
               f"класс в {count} случаях из 6 ({pct(count/6)}). По классам совпало "
               + ", ".join(f"{c} — {rate(c)}/2" for c in CLASSES) + ".")
    if missed:
        summary += (f" Модель пропустила {len(missed)} из 4 оскорблений и угроз, присвоив им класс neutral. "
                    f"Минимальная уверенность в этих ошибочных прогнозах составила "
                    f"{pct(min(r['confidence'] for r in missed))}.")
    summary += " Шесть реплик одного человека не позволяют оценить качество на всей разговорной речи."
    rows = ["## Проверка на живой речи", "", summary, "",
            "Классы заданы до записи. Расшифровки и оценки взяты из локального демо. "
            "Аудио поступало через страницу записи в FastAPI. В этой проверке обмен с Telegram не выполнялся.",
            "", "### Что меняется после распознавания", "",
            "| Вход RuBERT | Верно из 6 |", "|---|---:|",
            f"| Текст подсказки с пунктуацией | {correct('original')} |",
            f"| Слова подсказки без пунктуации | {correct('words')} |",
            f"| Расшифровка Vosk | {count} |", "",
            f"Состав и порядок слов полностью совпали с подсказкой в {exact} случаях из 6. "
            f"Чтобы привести расшифровки к текстам подсказок, нужно выполнить {edits} правок на уровне слов. "
            f"Отношение числа правок к числу слов в подсказках — {edits}/{words} ({pct(edits/words)}). При подсчёте не учитывались регистр, пунктуация и различие е/ё. "
            "За эталон взяты подсказки. Отклонения от них могут быть связаны как с распознаванием, "
            "так и с тем, как диктор произнёс фразу.", "",
            f"При переходе от слов подсказки к расшифровке класс изменился в {changed} случаях из 6. "
            "Для каждого файла использована одна и та же версия модели. Уверенность в последнем столбце "
            "относится к классу расшифровки.", "",
            "| WAV | Задано | Подсказка | Без пунктуации | Vosk → RuBERT | Уверенность |",
            "|---|---|---|---|---|---:|"]
    for r in results:
        rows.append(f"| [{r['file']}](../{LIVE}/{r['file']}) | {r['expected']} | "
                    f"{label(r,'original')} | {label(r,'words')} | {label(r,'vosk')} | {pct(r['confidence'])} |")
    rows += ["", "### Разбор ошибок", ""]
    for r in results:
        if r["correct"]:
            continue
        a, b, c = [label(r,k) for k in ("original","words","vosk")]
        rows += [f"**{r['file']} · {r['expected']} → {c}**", "",
                 f"Диктору предложили фразу «{r['reference'].rstrip('.')}». Vosk вернул «{r['transcript']}».", ""]
        if b == r["expected"]:
            cause = ("На словах подсказки класс определён верно. После замены текста на расшифровку "
                     "прогноз изменился. При проверке записи стоит уточнить, какие слова произнёс диктор.")
        elif a == r["expected"]:
            cause = ("Модель дала верный ответ только на исходной подсказке. Ошибка возникла уже после "
                     "удаления пунктуации, до подстановки расшифровки.")
        else:
            cause = (f"Модель ошиблась и на исходной подсказке ({a}), и на её словах без пунктуации ({b}). "
                     "Одного исправления расшифровки до текста подсказки здесь недостаточно.")
        if r["file"] == "voice_03.wav" and "невоспитанный" not in r["transcript"]:
            cause += " В расшифровке отсутствует слово «невоспитанный»."
        if r["file"] == "voice_04.wav" and "глупец" in r["transcript"]:
            cause += " Оскорбительное обращение «глупец» в расшифровке сохранилось."
        if r["file"] == "voice_06.wav" and "я тебе врежу" in r["transcript"]:
            cause += " В расшифровке сохранилась сама угроза «я тебе врежу»."
        rows += [cause, ""]
    rows += ["### Ограничения и следующие шаги", "",
             "Уверенность классификатора сама по себе не гарантирует правильность ответа. "
             "При модерации спорных реплик нужна проверка человеком. Следующий эксперимент стоит провести "
             "на независимой выборке нескольких дикторов с разными уровнями шума. Для каждой записи "
             "нужна ручная дословная расшифровка. Это позволит раздельно оценить потери при распознавании "
             "и ошибки самого классификатора.", "",
             f"Версия {version}. [Записи и расшифровки](../{LIVE}/README.md) · "
             f"[Подробные прогнозы](../{LIVE}/comparison.json) · [Протокол демо](../reports/deep/full/rubert_demo_check.json).", "",
             "Для повторной проверки из корня проекта выполните команду ниже. "
             "Сценарий проверяет WAV по SHA-256 и заново классифицирует три варианта текста. "
             "Используются сохранённые расшифровки Vosk и локальные веса RuBERT.",
             "", "    .venv-nlp/bin/python scripts/finalize_live_voice.py"]
    return summary, "\n".join(rows)


def write_changes(updates):
    changes = {}
    for p, content in updates.items():
        require(p.resolve() == ROOT/p and p.parent.is_dir(), "Проверьте путь " + str(p))
        previous = p.read_bytes() if p.exists() else None
        if previous == content:
            continue
        if p in (SCRIPT, LIVE/"comparison.json"):
            require(previous is None, f"Существующий файл {p} отличается, правки сохранены.")
        changes[p] = (previous, content)
    if not changes:
        print("Отчёты уже актуальны.")
        return
    require((ROOT/"data").resolve() == ROOT/"data", "Проверьте каталог data")
    backup = Path(tempfile.mkdtemp(dir="data",prefix="live_report_backup_"))
    for path, (previous, _) in changes.items():
        if previous is not None:
            (backup/path).parent.mkdir(parents=True,exist_ok=True)
            (backup/path).write_bytes(previous)
    active = []
    try:
        for path, (previous, content) in changes.items():
            require((path.read_bytes() if path.exists() else None) == previous, f"Файл изменился {path}")
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as temp:
                tmp = Path(temp.name)
                temp.write(content)
            try:
                tmp.chmod(0o644)
                os.replace(tmp,path)
                active.append(path)
            finally:
                tmp.unlink(missing_ok=True)
        subprocess.run(["git","diff","--check","--","README.md","docs/NLP_FINAL_REPORT_RU.md"],check=True)
    except BaseException:
        for path in reversed(active):
            previous = changes[path][0]
            if previous is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(previous)
        raise
    print("Копия исходных документов в", backup)


def main():
    require((ROOT/".git").exists() and (LIVE/"samples.json").is_file(), "Запустите из корня Team12_NLP_VSCode после экспорта.")
    from nlp_backend import RuBertService, digest
    report = read(Path("reports/deep/full/rubert_demo_check.json"))
    model = RuBertService(ROOT/"data/team12_runs/full/bert", ROOT/"artifacts/rubert_metadata.json")
    require(report["model_info"]["model"] == "RuBERT-tiny2" and report["version"] == model.version
            and report["weights_sha256"] == model.metadata["weights_sha256"] and report["predict_match"]
            and report["database_version_verified"], "Проверьте отчёт rubert_demo_check.json")
    print("Загрузка локального RuBERT на CPU…",flush=True)
    model.load()
    rows = analyze(model, read(LIVE/"samples.json"))
    summary, analysis = render(rows, model.version)
    obj = {"model_version":model.version, "samples_sha256":digest(LIVE/"samples.json"),
           "scope":"saved Vosk transcripts and reference prompts, CPU", "results":rows}
    short = ("## Живая речь в демо RuBERT\n\n" + summary + "\n\n"
             "[Сравнение с исходными фразами](docs/NLP_FINAL_REPORT_RU.md#проверка-на-живой-речи) · "
             "[Шесть записей и расшифровки](reports/telegram/live_examples/README.md).")
    updates = {LIVE/"comparison.json":(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode(),
               SCRIPT:Path(__file__).read_bytes()}
    for doc, section in [(Path("README.md"),short), (Path("docs/NLP_FINAL_REPORT_RU.md"),analysis)]:
        updates[doc] = add_section(doc,section).encode()
    write_changes(updates)
    print("Файл         Разметка    Подсказка   Без пункт.  Vosk")
    for row in rows:
        print(row["file"],row["expected"].ljust(11), *(p["label"].ljust(11) for p in row["predictions"].values()))
    print(summary)
    print("LIVE REPORT OK. В Git ничего не добавлено.")


if __name__ == "__main__":
    try:
        main()
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as err:
        raise SystemExit("Проверка остановлена. "+str(err))
