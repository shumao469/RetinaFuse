"""Replay a trusted local B or control bundle against its saved held-out predictions."""
import argparse, hashlib, importlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

root = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--model', choices=['RetinaFuse-B','Frame-only','Equal-fusion','Global-weight-fusion'], default='RetinaFuse-B')
ap.add_argument('--fold', type=int, choices=range(1,6), required=True)
ap.add_argument('--seed', type=int, choices=[42,1042,2042], required=True)
ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
args = ap.parse_args()
arm, name = {'RetinaFuse-B':('primary','Matched-RetinaFuse'),
             'Frame-only':('primary','Matched-frame'),
             'Equal-fusion':('fixed_controls','Equal-softmax'),
             'Global-weight-fusion':('fixed_controls','Global-softmax')}[args.model]
sys.path.insert(0, str(root/arm/'code'))
from models import Model
run = root/'runs'/f'fold{args.fold}_{name}_v2_seed{args.seed}'
path = run/'final/bundle.pt'
lock = json.loads((run/'selection_locked.json').read_text(encoding='utf-8'))
assert hashlib.sha256(path.read_bytes()).hexdigest() == lock['final_checkpoint_sha256']
# PyTorch bundles are pickle files. Load only trusted study checkpoints.
bundle = torch.load(path, map_location='cpu', weights_only=False)
meta = pd.read_csv(root/'data/animal_manifest.csv')
ids = meta.loc[meta.outer_fold.eq(args.fold),'animal_id'].tolist()
xs, ss = [], []
for ident in ids:
    with np.load(root/'derived_input'/f'{ident}.npz', allow_pickle=False) as z:
        xs.append(z['event_volume'].astype('float32')); ss.append(z['v2_stats'].astype('float32'))
x = torch.from_numpy(np.stack(xs)); s = torch.from_numpy((np.stack(ss)-bundle['mean'])/(bundle['std']+1e-8))
torch.set_num_threads(2); torch.backends.cudnn.benchmark=False
net = Model(name).to(args.device).eval(); logits=[]
with torch.no_grad():
    for state in bundle['states']:
        net.load_state_dict(state)
        logits.append(torch.cat([net(x[i:i+8].to(args.device), s[i:i+8].to(args.device)).cpu()
                                 for i in range(0,len(x),8)]))
p = torch.stack(logits).mean(0).softmax(1)[:,1].numpy()
expected = pd.read_csv(run/'predictions.csv').set_index('animal_id').loc[ids,'probability'].to_numpy()
error = float(np.max(np.abs(p-expected)))
print(f'{len(ids)} sources; maximum absolute error {error:.8g}')
if error > 2e-5: raise SystemExit('Replay mismatch')
