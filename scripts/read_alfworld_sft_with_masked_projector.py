"""Apply the latest ALFWorld Figure 2 projector to the saved observation-only SFT histories."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import torch

from alfworld_mixed_generative_data import DATA, REFERENCE, ROOT, RUN
from data.tokenizer_utils import build_history_string
from decoder_task_io import rows
from evaluate_alfworld_mixed_generative import BASELINE, write_rows
from generative_alfworld import episodes, run_config
from state_probe_common import digest

prior=BASELINE/'reader_sft_native'
sys.path.insert(0,str(prior))
from reference_reader import Readers, transcript

@torch.inference_mode()
def main():
    run=ROOT/'runs/alfworld_masked_projector_3k'
    out=RUN/'sft_latest_wm_reader'
    weights=run/'projection.pt'
    model=json.loads((REFERENCE/'training_summary.json').read_text())
    assert digest(weights)==model['projection_sha256']
    assert digest(prior/'reference_reader.py')==json.loads((BASELINE/'reader_shared/config.json').read_text())['source']
    done=json.loads((BASELINE/'complete.json').read_text())['files']
    cfg=json.loads((BASELINE/'config.json').read_text())
    assert cfg['dataset']==model['recipe']['dataset_manifest_sha256']==digest(DATA/'manifest.json')
    reader=Readers(shared=True)
    reader.adapter.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    traces=episodes()['dev']
    assert set(traces)==set(cfg['trajectory_ids'])
    question=defaultdict(list)
    for family in ('state','inverse'):
        for r in rows(DATA/f'{family}_dev.jsonl.gz'):
            question[r['trajectory_id'],r['timestep']].append(r)
    run_config(out,dict(source=digest(__file__),reference_reader=digest(prior/'reference_reader.py'),
                        projection_sha256=digest(weights),forecast_manifest=digest(BASELINE/'complete.json'),
                        mask='omit final explicit command only on inverse, retain generated successor observation'))
    paths=defaultdict(list)
    memo={}
    counts=[]
    def format_state(goal,steps):
        return build_history_string(goal,steps,reader.history_budget,reader.bert_tok)
    for h in range(1,11):
        name=f'horizon_{h:02d}.jsonl.gz'
        assert digest(BASELINE/name)==done[name]
        jobs=[]
        records=[]
        for f in rows(BASELINE/name):
            tid,s,t=f['trajectory_id'],f['start'],f['end']
            key=tid,s
            ep=traces[tid]
            paths[key].append(f['prediction'])
            assert len(paths[key])==h==t-s
            steps=transcript(ep,s,paths[key])
            ordinary=(format_state(ep.goal,steps),)
            assert steps[-2]['action']==ep.actions[t-1] and steps[-1]['action'] is None
            before=[*steps[:-2],dict(obs=steps[-2]['obs'],action=None)]
            masked=(format_state(ep.goal,before),format_state(ep.goal,[*before,steps[-1]]))
            for r in question[tid,t]:
                if r['task']=='inverse': assert r['answers']==[ep.actions[t-1]]
                job=(r['prompt'],masked if r['task']=='inverse' else ordinary)
                records.append(dict(trajectory_id=tid,start=s,end=t,horizon=h,task=r['task'],answers=r['answers']))
                jobs.append(job)
        file=out/f'qa_{h:02d}.jsonl.gz'
        if file.exists():
            for r,job,old in zip(records,jobs,rows(file),strict=True):
                assert all(old[k]==v for k,v in r.items())
                memo[job]=old['prediction']
        else:
            pending=[job for job in dict.fromkeys(jobs) if job not in memo]
            for i in range(0,len(pending),1024):
                memo.update(reader.shared(pending[i:i+1024],96))
            for r,j in zip(records,jobs,strict=True): r['prediction']=memo[j]
            write_rows(file,records)
        counts.append(len(records))
        print('completed',h,counts[-1],flush=True)
    assert sum(counts)==158168
    (out/'complete.json').write_text(json.dumps(dict(projection_sha256=digest(weights),
                        questions=sum(counts),files={p.name:digest(p) for p in sorted(out.glob('*.gz'))}),indent=2)+'\n')
if __name__=='__main__':main()
