"""Small test suite without downloaded weights or network access."""
from dataclasses import dataclass
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import sys
import os

from app import nlp_backend as backend
from scripts import class_report


@dataclass(frozen=True)
class Settings:
    model_path: str = 'joblib'
    metadata_path: str = 'baseline'
    model_version: str = 'baseline'


class TestClasses(unittest.TestCase):
    def test_metrics(self):
        rows = class_report.metrics([[6, 2, 0], [1, 1, 0], [2, 1, 0]])
        self.assertAlmostEqual(rows[0][1], 6/9)
        self.assertAlmostEqual(rows[0][2], 6/8)
        self.assertAlmostEqual(rows[0][3], 12/17)
        self.assertEqual(rows[2], ('toxic', 0., 0., 0., 3))

    def test_invalid_matrix(self):
        for matrix in ([], [[0, 0, -1]]*3, [[0, 1.5, 2]]*3):
            with self.assertRaises(ValueError):
                class_report.metrics(matrix)

    def test_full_report(self):
        root = Path(__file__).resolve().parents[1]
        generated = class_report.build(root)
        for key in ('per_class.csv', 'per_class.md'):
            dest = 'reports/deep/full/'+key
            self.assertEqual((root/dest).read_text(encoding='utf-8'), generated[dest])
        spec = class_report.read(root/'artifacts/rubert_metadata.json')
        data = class_report.read(root/'reports/deep/full/comparison.json')
        self.assertEqual(spec['classes'], backend.CLASSES)
        self.assertEqual(spec['split_sha256'], data['spec']['split_sha256'])
        self.assertEqual(spec['test_macro_f1'], data['test']['bert']['macro_f1'])
        self.assertEqual(spec['val_macro_f1'], data['validation']['bert']['macro_f1'])


class TestBackend(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root/'model.safetensors'
        self.file.write_bytes(b'fixture')
        self.meta = self.root/'meta.json'
        self.meta.write_text(json.dumps(dict(model=backend.NAME, classes=backend.CLASSES,
            max_len=96, weights_sha256=backend.digest(self.file), tokenizer_files={})))
        env = patch.dict(os.environ, MODEL_BACKEND='rubert', RUBERT_DIR=str(self.root),
                         RUBERT_METADATA=str(self.meta))
        env.start()
        self.addCleanup(env.stop)

    def test_default_and_wrong_selection(self):
        os.environ.pop('MODEL_BACKEND')
        settings = Settings()
        base = Mock()
        self.assertIs(backend.select_backend(settings, base)[0], settings)
        base.assert_called_once_with('joblib','baseline')
        os.environ['MODEL_BACKEND'] = 'other'
        with self.assertRaises(ValueError):
            backend.select_backend(settings, base)

    def test_hash_and_version(self):
        settings, model = backend.select_backend(Settings(), None)
        self.assertEqual(settings.model_version, 'rubert-'+backend.digest(self.file)[:16])
        self.file.write_bytes(b'different')
        with self.assertRaises(ValueError):
            model.load()
        self.assertFalse(model.loaded)

    def test_classifier(self):
        tokenizer = Mock(return_value={})
        model = Mock()
        model.config.id2label = dict(enumerate(backend.CLASSES))
        model.to.return_value.eval.return_value = model
        model.return_value.logits.softmax.return_value = [Mock()]
        model.return_value.logits.softmax.return_value[0].tolist.return_value = [.1,.2,.7]
        tf = Mock()
        tf.AutoTokenizer.from_pretrained.return_value = tokenizer
        tf.AutoModelForSequenceClassification.from_pretrained.return_value = (model,{})
        with patch.dict(sys.modules, torch=SimpleNamespace(inference_mode=nullcontext), transformers=tf):
            _, service = backend.select_backend(Settings(), None)
            service.load()
            result = service.predict('  ВСЁ    работает ')
        self.assertEqual(tokenizer.call_args.args[0], ['все работает'])
        self.assertEqual(result['label'], 'toxic')
        self.assertTrue(tf.AutoModelForSequenceClassification.from_pretrained.call_args.kwargs['local_files_only'])
        self.assertEqual(result['probabilities']['offensive'], .2)


if __name__ == '__main__':
    unittest.main()
