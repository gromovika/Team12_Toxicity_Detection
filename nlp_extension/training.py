"""Train and select by validation macro-F1. See compare_all for holdout evaluation."""
import argparse
import random
import time
from pathlib import Path
import numpy as np
import torch
from nlp_extension.study import LABELS, SEED, env, load, paths, record, score, write

def device(request):
    if request != 'auto':
        return torch.device(request)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def batch_logits(net,encode,texts,dev):
    inputs = {k:v.to(dev) for k,v in encode(texts).items()}
    output = net(**inputs)
    return output.logits if hasattr(output,'logits') else output

@torch.inference_mode()
def probabilities(net,encode,texts,batch,dev):
    net.eval()
    texts = list(texts)
    return np.concatenate([batch_logits(net,encode,texts[i:i+batch],dev).softmax(-1).cpu().numpy()
                           for i in range(0,len(texts),batch)])

def draw(history,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,key,title in zip(axes,['train_loss','val_macro_f1'],['Train loss','Validation macro-F1']):
        ax.plot([row['epoch'] for row in history],[row[key] for row in history],marker='o')
        ax.set(title=title,xlabel='Epoch',xticks=[r['epoch'] for r in history])
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path,dpi=130)
    plt.close(fig)

def restore(name,cache,report,dev):
    folder = cache/name
    p = report['parameters']
    if name=='cnn':
        from nlp_extension.deep_model import prepare
        model,encode,_ = prepare([],folder,p['max_len'],restore=True)
        model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    else:
        from nlp_extension.transformer_model import prepare
        model,encode,_ = prepare(folder,p['max_len'],p['revision'],restore=True)
    return model.to(dev).eval(),encode

def main(name):
    p = argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    p.add_argument('--batch',type=int,default=64 if name=='cnn' else 16)
    p.add_argument('--epochs',type=int,default=6 if name=='cnn' else 3)
    p.add_argument('--patience',type=int,default=2)
    p.add_argument('--lr',type=float,default=.001 if name=='cnn' else 3e-5)
    p.add_argument('--max-len',type=int,default=96)
    if name=='cnn':
        p.add_argument('--vectors',type=Path,help='Optional Russian fastText .vec or .vec.gz')
    else:
        p.add_argument('--revision',default='main')
    a = p.parse_args()
    if a.smoke:
        a.epochs = 1
    if min(a.epochs,a.batch,a.patience,a.lr)<=0 or not 4<=a.max_len<=512:
        p.error('Check batch, epochs, patience, lr and max-len')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    dev = device(a.device)
    print(name,dev,flush=True)
    (train,val,_),spec = load(a.smoke)
    out,cache = paths(a.smoke)
    folder = cache/name
    folder.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    report_path = out/(name+'.json')
    report_path.unlink(missing_ok=True)
    if name=='cnn':
        from nlp_extension.deep_model import prepare
        model,encode,info = prepare(train.text_clean,folder,a.max_len,a.vectors)
    else:
        from nlp_extension.transformer_model import prepare
        model,encode,info = prepare(folder,a.max_len,a.revision)
    model = model.to(dev)
    optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr)
    y = np.array([LABELS.index(v) for v in train.label])
    x = train.text_clean.tolist()
    weights = np.sqrt(len(y)/(len(LABELS)*np.bincount(y)))
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=dev))
    params = dict(batch_size=a.batch,epochs=a.epochs,lr=a.lr,max_len=a.max_len,
                  patience=a.patience,device=str(dev),class_weights=weights.tolist(),**info)
    rng = np.random.default_rng(SEED)
    best,stale,history = -1.,0,[]
    for epoch in range(1,a.epochs+1):
        model.train()
        order = rng.permutation(len(y))
        total = 0.
        start = time.monotonic()
        for i in range(0,len(y),a.batch):
            ix = order[i:i+a.batch]
            optimizer.zero_grad(set_to_none=True)
            logits = batch_logits(model,encode,[x[j] for j in ix],dev)
            loss = criterion(logits,torch.as_tensor(y[ix],dtype=torch.long,device=dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total += loss.item()*len(ix)
            if i%(a.batch*250)==0:
                print(f'{name} epoch {epoch}, {i+len(ix)}/{len(y)}',flush=True)
        pv = probabilities(model,encode,val.text_clean,a.batch,dev)
        metrics = score(val.label,pv)
        value = metrics['macro_f1']
        history.append(dict(epoch=epoch,train_loss=total/len(y),val_macro_f1=value,seconds=time.monotonic()-start))
        print(history[-1],flush=True)
        write(out/(name+'_history.json'),history)
        if value>best:
            best,stale,best_epoch = value,0,epoch
            best_metrics = record(name,out,'val',val.label,pv)
            if name=='cnn':
                torch.save(model.state_dict(),folder/'best.pt')
            else:
                model.save_pretrained(folder,safe_serialization=True)
                from transformers import AutoTokenizer
                AutoTokenizer.from_pretrained(info['model'],revision=info['revision'],local_files_only=True).save_pretrained(folder)
        else:
            stale+=1
            if stale>=a.patience:
                break
    draw(history,out/(name+'_curves.png'))
    write(report_path,dict(spec=spec,environment=env(),parameters=params,best_epoch=best_epoch,
                          validation=best_metrics,history=history))
    print('Saved',report_path,flush=True)
