## Сравнение моделей на корпусе ok.ru

Выбор по максимальному Macro-F1 на validation. При равенстве сравниваются recall угроз, затем accuracy. Все кандидаты обучались на одном train с seed 42. Ранее использованный test служит для итоговой оценки.

| Выборка | Модель | Accuracy | Macro-F1 | Weighted-F1 | PR-AUC¹ | Recall toxic |
|---|---|---:|---:|---:|---:|---:|
| validation | Naive Bayes | 0.9149 | 0.6322 | 0.8993 | 0.8460 | 0.1722 |
| validation | Logistic Regression | 0.9416 | 0.8513 | 0.9430 | 0.9295 | 0.8938 |
| validation | Ансамбль | 0.9549 | 0.8813 | 0.9534 | 0.9326 | 0.8107 |
| validation | TextCNN | 0.9623 | 0.8918 | 0.9619 | 0.9377 | 0.8498 |
| validation | RuBERT-tiny2 | 0.9740 | 0.9228 | 0.9742 | 0.9675 | 0.8987 |
| test | Naive Bayes | 0.9147 | 0.6436 | 0.8995 | 0.8450 | 0.1990 |
| test | Logistic Regression | 0.9433 | 0.8572 | 0.9444 | 0.9250 | 0.8803 |
| test | Ансамбль | 0.9539 | 0.8770 | 0.9521 | 0.9285 | 0.7985 |
| test | TextCNN | 0.9610 | 0.8881 | 0.9605 | 0.9341 | 0.8413 |
| test | RuBERT-tiny2 | 0.9742 | 0.9218 | 0.9743 | 0.9658 | 0.9023 |

¹ Average precision для каждого класса против остальных, затем невзвешенное среднее по трём классам. ROC-AUC также применима к многоклассовым данным, но в этом сравнении для редких классов выбрана AP.

Кандидат для бота по validation — **RuBERT-tiny2** (Macro-F1 0.9228). До проверки задержки, полноты обнаружения угроз и интеграционных тестов в API сохраняется исходная Logistic Regression.

**TextCNN**. Лучшая эпоха 1. Параметры `{"batch_size": 64, "epochs": 6, "lr": 0.001, "max_len": 96, "patience": 2, "device": "mps", "class_weights": [0.6266359922428881, 1.6113848747917459, 3.82850031748478], "dimension": 300, "source": "cc.ru.300.vec.gz", "matched": 38502, "vocab_size": 40000, "trainable": true}`.

**RuBERT-tiny2**. Лучшая эпоха 2. Параметры `{"batch_size": 16, "epochs": 3, "lr": 3e-05, "max_len": 96, "patience": 2, "device": "mps", "class_weights": [0.6266359922428881, 1.6113848747917459, 3.82850031748478], "model": "cointegrated/rubert-tiny2", "revision": "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae", "frozen_layers": 0, "trainable": "all layers + classification head"}`.

Окружение запуска — `{"python": "3.12.16", "system": "Darwin", "arch": "arm64", "torch": "2.16.0", "numpy": "2.2.6", "scikit-learn": "1.9.1", "transformers": "4.53.3", "pandas": "2.3.3", "tokenizers": "0.21.4", "huggingface_hub": "0.36.2", "safetensors": "0.8.0", "joblib": "1.6.0"}`.
