"""Repeat the synthetic ASR experiment with macOS Milena, preserving eSpeak results."""
import csv
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from telegram_voice.audio import decode
from telegram_voice.tts_eval import EXAMPLES, evaluate


def main():
    out = Path('data/voice_synthetic_milena')
    report = Path('reports/telegram/asr_milena.json')
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as temp:
        raw = Path(temp) / 'voice.aiff'
        for i, (label, ref) in enumerate(EXAMPLES, 1):
            clean = out / f'{i:02d}_clean.wav'
            noisy = out / f'{i:02d}_noisy.wav'
            raw.unlink(missing_ok=True)
            subprocess.run(['say', '-v', 'Milena', '-r', '145', '-o', str(raw), ref], check=True, timeout=90)
            duration = decode(raw, clean)
            with wave.open(str(clean), 'rb') as f:
                params = f.getparams()
                x = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(float)
            rms = np.sqrt(np.mean(x*x))
            if not rms:
                raise ValueError(f'Silent audio: {clean}')
            noise = rng.normal(0, 1, len(x))
            noise *= rms / (10**(10/20) * np.sqrt(np.mean(noise*noise)))
            with wave.open(str(noisy), 'wb') as f:
                f.setparams(params)
                f.writeframes(np.clip(np.rint(x+noise), -32768, 32767).astype('<i2').tobytes())
            for p, condition in ((clean, 'clean'), (noisy, 'noise_10db')):
                rows.append({'file': p.name, 'label': label, 'reference': ref, 'condition': condition, 'seconds': duration, 'source': 'synthetic_macos_milena'})
    with (out / 'manifest.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Generated {len(rows)} audio files ({sum(r["seconds"] for r in rows):.1f} seconds).')
    evaluate(out, Path('data/vosk-model-small-ru-0.22'), Path('artifacts/baseline_model.joblib'), report)
    # The existing evaluator hardcodes the top-level source to eSpeak.
    result = json.loads(report.read_text(encoding='utf-8'))
    result['source'] = 'synthetic_macos_milena'
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Saved: {report}')


if __name__ == '__main__':
    main()
