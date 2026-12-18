"""Count exact forms in each partition and compare token sequences to train."""
import re
import sys
import json
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from mlops.data import CLASSES, read_labeled_dataset, normalize_text, split_like_original, dataset_sha256

def tokens(text):
    return ' '.join(re.findall(r'\w+', normalize_text(text)))

def main():
    data = root/'data/dataset.txt.zip'
    if not data.exists():
        data=data.with_suffix('')
    sha=dataset_sha256(data)
    if sha!=json.loads((root/'artifacts/baseline_metadata.json').read_text(encoding='utf8'))['dataset_sha256']:
        raise ValueError('Изменился исходный корпус')
    parts = split_like_original(read_labeled_dataset(data)[0],seed=42)
    voice=json.loads((root/'reports/telegram/asr_milena.json').read_text(encoding='utf8'))
    refs={tokens(s['reference']) for s in voice['samples']}
    train=set()
    for part,frame in zip(['train','validation','test'],parts):
        words=frame.text_clean.map(tokens)
        print(part,len(frame),'voice matches',len(set(words)&refs))
        for label in CLASSES:
            seq=words[frame.label==label]
            counts=Counter(w for t in seq for w in set(t.split()))
            print(label,len(seq),{w:counts[w] for w in ['ударю','побью','сломаю','бездарный','расстрелять']},
                  'я тебя',sum(' я тебя ' in ' '+t+' ' for t in seq),
                  'train matches',sum(t in train for t in seq))
        if part=='train':
            train={t for t in words if t}
if __name__=='__main__':
    main()
