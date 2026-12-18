"""Model selection for the shared HTTP and Telegram prediction path."""
import hashlib
import json
import os
import re
import threading
from dataclasses import replace
from pathlib import Path

CLASSES = ['neutral', 'offensive', 'toxic']
NAME = 'RuBERT-tiny2'
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def normalize(text):
    return re.sub(r'\s+', ' ', text.lower().replace('ё', 'е')).strip()


class RuBertService:
    def __init__(self, directory, metadata):
        self.directory = Path(directory)
        self.metadata = read(Path(metadata))
        self.classes = list(CLASSES)
        if (self.metadata['classes'] != CLASSES or self.metadata['model'] != NAME
                or not re.fullmatch('[a-f0-9]{64}', self.metadata['weights_sha256'])):
            raise ValueError('Некорректные метаданные RuBERT')
        self.version = 'rubert-' + self.metadata['weights_sha256'][:16]
        self.loaded = False
        self.lock = threading.Lock()

    def load(self):
        if self.loaded:
            return
        if digest(self.directory/'model.safetensors') != self.metadata['weights_sha256']:
            raise ValueError('Контрольная сумма RuBERT не совпала. Проверьте обученные веса.')
        for name, value in self.metadata['tokenizer_files'].items():
            if Path(name).name != name or digest(self.directory/name) != value:
                raise ValueError('Изменились файлы конфигурации или токенизатора')
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        opts = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(self.directory, **opts)
        model, info = AutoModelForSequenceClassification.from_pretrained(
            self.directory, use_safetensors=True, output_loading_info=True, **opts)
        if any(info.get(k) for k in ('missing_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError('Не все веса классификатора загружены')
        if model.config.id2label != dict(enumerate(CLASSES)):
            raise ValueError('Порядок классов в checkpoint изменился')
        self.model = model.to('cpu').eval()
        self.loaded = True

    def predict(self, text):
        if not self.loaded:
            raise RuntimeError('Сначала загрузите модель')
        with self.lock, self.torch.inference_mode():
            encoded = self.tokenizer([normalize(text)], truncation=True, padding='max_length',
                                     max_length=self.metadata['max_len'], return_tensors='pt')
            values = self.model(**encoded).logits.softmax(-1)[0].tolist()
        if not all(0 <= v <= 1 for v in values) or abs(sum(values)-1) > 1e-5:
            raise RuntimeError('Некорректное распределение классов')
        probs = dict(zip(CLASSES, values, strict=True))
        return {'label': max(probs, key=probs.get), 'probabilities': probs}


def select_backend(settings, baseline_cls):
    name = os.getenv('MODEL_BACKEND', 'baseline').strip().lower()
    if name == 'baseline':
        return settings, baseline_cls(settings.model_path, settings.metadata_path)
    if name != 'rubert':
        raise ValueError('MODEL_BACKEND должен быть baseline или rubert')
    directory = Path(os.getenv('RUBERT_DIR', ROOT/'data/team12_runs/full/bert'))
    metadata = Path(os.getenv('RUBERT_METADATA', ROOT/'artifacts/rubert_metadata.json'))
    service = RuBertService(directory, metadata)
    return replace(settings, model_version=service.version), service
