"""Materialize immutable local inputs. Hard links avoid a second physical copy of frozen weights."""
import hashlib
import json
import os
from pathlib import Path
import shutil

bundle = Path(__file__).resolve().parent
repo = bundle.parents[4]
inputs = bundle/'inputs'
paths = {}

def add(source, dest):
    source = source.resolve(strict=True)
    dest = inputs/dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        try:
            os.link(source,dest)
        except OSError:
            shutil.copyfile(source,dest)
    def sha(p):
        with p.open('rb') as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(8 * 1024**2), b''):
                h.update(block)
            return h.hexdigest()
    paths[str(dest.relative_to(inputs))] = sha(dest)
    if not source.samefile(dest):
        assert sha(source)==paths[str(dest.relative_to(inputs))]

data = repo/'data/decoder_tasks/alfworld'
for name in ('manifest.json','frames.jsonl.gz',*(f'state_{s}.jsonl.gz' for s in ('train','dev','test'))):
    add(data/name,Path('data')/name)
views = repo/'runs/decoder_tasks/views'
for name in ('manifest.json','current.npy'):
    add(views/name,Path('views')/name)
dyn = json.loads((repo/'runs/rollout_probes_modernbert_fixed_mean_b64_6k/run.json').read_text())
candidate = dyn['candidates']['step_006000']
add(Path(candidate['checkpoint']),'dynamics.pt')
assert paths['dynamics.pt']==candidate['checkpoint_sha256']
cache = repo/'.cache/runtime/hf-home/hub'
qwen = cache/'models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c'
for model,folder in ((qwen,'qwen'),(Path(dyn['backbone']),'bert')):
    for file in sorted(model.iterdir()):
        if file.is_file(): add(file,Path(folder)/file.name)
(inputs/'manifest.json').write_text(json.dumps(dict(sha256=paths,dynamics_model=dyn['model'],qwen_snapshot=qwen.name,
    bert_snapshot=Path(dyn['backbone']).name,split_sha256=dyn['split_sha256']),indent=2)+'\n')
