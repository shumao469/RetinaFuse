"""Use the repository's pinned upstream source, without redistributing it."""
from pathlib import Path
import hashlib, shutil, subprocess, sys
root=Path(__file__).resolve().parents[1]
subprocess.run([sys.executable,str(root/'scripts/fetch_sources.py')],cwd=root,check=True)
src=root/'benchmark/vendor/retinafuse_core.py'
expected='34f0bd0d1c2f60788b0ae0dd181f9eb958f39cb7bfdd603e67159ca3790366b8'
assert hashlib.sha256(src.read_bytes()).hexdigest()==expected
dest=Path(__file__).resolve().parent/'vendor/train_fusion.py'
dest.parent.mkdir(exist_ok=True)
shutil.copyfile(src,dest)
print('Pinned vendor source verified')
