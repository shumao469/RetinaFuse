from pathlib import Path
import hashlib,json,os,tempfile
ROOT=Path(__file__).resolve().parents[2]
CFG=json.loads((Path(__file__).resolve().parents[1]/'protocol.json').read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def write_json(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(temp,p)
def ensure():
    for d in ['data','audit','runs','results','logs','vendor']:(ROOT/d).mkdir(exist_ok=True)

CFG['input_cache']=str(ROOT/'derived_input')
