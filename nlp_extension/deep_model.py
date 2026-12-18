"""TextCNN. Fit the word vocabulary exclusively on the training partition."""
import gzip
import json
import re
from collections import Counter
import torch
from torch import nn
from nlp_extension.study import LABELS, write

def words(text):
    return re.findall(r'\w+|[^\w\s]',text)

class TextCNN(nn.Module):
    def __init__(self,n,dim):
        super().__init__()
        self.embedding = nn.Embedding(n,dim,padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(dim,64,k) for k in (2,3,4))
        self.output = nn.Sequential(nn.Dropout(.3),nn.Linear(192,len(LABELS)))

    def forward(self,input_ids):
        x = self.embedding(input_ids).transpose(1,2)
        return self.output(torch.cat([layer(x).relu().amax(dim=2) for layer in self.filters],1))

def prepare(train,folder,length,vectors=None,restore=False):
    if restore:
        vocab = json.loads((folder/'vocab.json').read_text())
        info = json.loads((folder/'embedding.json').read_text())
        model = TextCNN(len(vocab)+2,info['dimension'])
    else:
        counts = Counter(token for text in train for token in words(text))
        vocab = {token:i for i,(token,_) in enumerate(counts.most_common(40000),2)}
        dim = 96
        if vectors:
            opener = gzip.open if str(vectors).endswith('.gz') else open
            with opener(vectors,'rt',encoding='utf8') as stream:
                _,dim = map(int,stream.readline().split())
                model = TextCNN(len(vocab)+2,dim)
                matched = 0
                with torch.no_grad():
                    for row in stream:
                        token,_,raw = row.rstrip().partition(' ')
                        if token in vocab:
                            model.embedding.weight[vocab[token]].copy_(torch.tensor(list(map(float,raw.split()))))
                            matched += 1
            if matched==0:
                raise ValueError('Нет совпадений с русским словарём')
        else:
            model = TextCNN(len(vocab)+2,dim)
            matched = 0
        info = {'dimension':dim,'source':vectors.name if vectors else 'trainable nn.Embedding',
                'matched':matched,'vocab_size':len(vocab),'trainable':True}
        write(folder/'vocab.json',vocab)
        write(folder/'embedding.json',info)

    def encode(texts):
        rows = []
        for text in texts:
            ids = [vocab.get(w,1) for w in words(text)[:length]]
            rows.append(ids+[0]*(length-len(ids)))
        return {'input_ids':torch.tensor(rows,dtype=torch.long)}
    return model,encode,info

if __name__=='__main__':
    from nlp_extension.training import main
    main('cnn')
