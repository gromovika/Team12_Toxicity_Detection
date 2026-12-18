"""Full fine-tuning, including embeddings, encoder blocks and classification head."""
from nlp_extension.study import LABELS

MODEL_ID = 'cointegrated/rubert-tiny2'

def prepare(folder,length,revision='main',restore=False):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if restore:
        tokenizer = AutoTokenizer.from_pretrained(folder,local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,
                                                                    use_safetensors=True)
        sha = revision
    else:
        from huggingface_hub import model_info
        sha = model_info(MODEL_ID,revision=revision).sha
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID,revision=sha,trust_remote_code=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID,revision=sha,use_safetensors=True,trust_remote_code=False,
            num_labels=len(LABELS),id2label=dict(enumerate(LABELS)),label2id={s:i for i,s in enumerate(LABELS)})
    model.requires_grad_(True)
    def encode(texts):
        return tokenizer(texts,truncation=True,max_length=length,padding='max_length',return_tensors='pt')
    return model,encode,{'model':MODEL_ID,'revision':sha,'frozen_layers':0,'trainable':'all layers + classification head'}

if __name__=='__main__':
    from nlp_extension.training import main
    main('bert')
