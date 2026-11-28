"""Create a local annotation CSV from a Telegram Desktop JSON export.
Use only public or consented chats. Never commit the exported or annotated text.
"""
import argparse, csv, hashlib, json, re, random
from pathlib import Path

def flatten(value):
    if isinstance(value,str): return value
    if isinstance(value,list): return ''.join(flatten(v) for v in value)
    if isinstance(value,dict): return str(value.get('text',''))
    return ''

def mask(text):
    text=re.sub(r'https?://\S+|www\.\S+|t\.me/\S+', ' [URL] ', text, flags=re.I)
    text=re.sub(r'(?<!\w)@[\w]{2,}', '[USER]',text)
    text=re.sub(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b','[EMAIL]',text)
    return re.sub(r'(?<!\w)\+?\d[\d ()-]{8,}\d(?!\w)','[NUMBER]',text)

def prepare(path,out,limit,seed,group_key=None):
    payload=json.loads(path.read_text(encoding='utf-8'))
    if 'messages' not in payload: raise ValueError('Export a single chat as JSON (Telegram Desktop)')
    group=str(group_key or payload.get('id') or payload.get('name') or path.stem)
    group_id=hashlib.sha256(group.encode()).hexdigest()[:16]
    rows=[]
    for m in payload['messages']:
        if m.get('type')!='message': continue
        text=mask(flatten(m.get('text',''))).strip()
        if not text or not m.get('date'): continue
        rows.append({'text':text,'label':'','label_a':'','label_b':'','source':'telegram','date':m['date'],'group_id':group_id})
    rng=random.Random(seed); rng.shuffle(rows); rows=rows[:limit]
    if not rows: raise ValueError('No text messages found')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f'Prepared {len(rows)} rows. Review residual personal information and annotate manually. File is local only.')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('export',type=Path); p.add_argument('out',type=Path); p.add_argument('--limit',type=int,default=1000); p.add_argument('--seed',type=int,default=42); p.add_argument('--group-key'); a=p.parse_args(); prepare(a.export,a.out,a.limit,a.seed,a.group_key)
