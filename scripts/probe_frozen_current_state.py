"""Fit current-state probes directly to ModernBERT's final token representations."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from compare_rollout_probes import scores, write_csv
from state_probe_common import digest, records, save
from train_state_probes import fit_and_score, make_examples


@torch.inference_mode()
def extract(reference, run):
    manifest = json.loads((reference/'run.json').read_text())
    split = json.loads((reference/'split.json').read_text())
    assert digest(reference/'split.json') == manifest['split_sha256']
    labels = reference/'labelled_trajectories.jsonl'
    assert digest(labels) == json.loads((reference/'labels_summary.json').read_text())['labelled_sha256']
    backbone = Path(manifest['backbone'])
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
    model = AutoModel.from_pretrained(backbone, local_files_only=True).eval().cuda()
    model.requires_grad_(False)
    assert model.config.model_type == 'modernbert' and tokenizer.padding_side == 'right'

    budget = manifest['max_history_tokens']
    context = budget + tokenizer.num_special_tokens_to_add(pair=False)
    metadata = reference/'features/examples.jsonl'
    description = dict(workflow='direct_frozen_current_state', candidates=['cls', 'masked_mean'],
                       backbone=str(backbone), model=dict(latent_dim=model.config.hidden_size),
                       seed=manifest['seed'], split_sha256=manifest['split_sha256'],
                       dataset_sha256=manifest['dataset_sha256'], labelled_sha256=digest(labels),
                       examples_sha256=digest(metadata), weight_sha256=digest(backbone/'model.safetensors'),
                       tokenizer_sha256=digest(backbone/'tokenizer.json'), max_history_tokens=budget,
                       context=context, encoder_training_scope='frozen pretrained encoder')
    run.mkdir(parents=True, exist_ok=True)
    cache = run/'features'
    cache.mkdir(exist_ok=True)
    if (run/'run.json').exists():
        if json.loads((run/'run.json').read_text()) != description:
            raise ValueError('Cached run identity differs from requested baseline')
    else:
        save(run/'run.json', description)
    examples, histories = make_examples(records(labels), split['assignment'], tokenizer, budget, context)
    assert examples == records(metadata), 'Input token IDs, order, split or targets differ from JEPA probes'
    shutil.copyfile(metadata, cache/'examples.jsonl')
    for start in range(0,len(examples),512):
        end = min(start+512, len(examples))
        shard = cache/f'{start:06d}_{end:06d}.npz'
        if shard.exists():
            with np.load(shard) as values:
                assert set(values.files) == set(description['candidates'])
                assert all(values[k].shape == (end-start, model.config.hidden_size)
                           and np.isfinite(values[k]).all() for k in values.files)
            continue
        pooled = {k: [] for k in description['candidates']}
        for offset in range(start,end,32):
            batch = tokenizer(histories[offset:min(offset+32,end)], padding=True, truncation=True,
                              max_length=context, return_tensors='pt').to('cuda')
            assert (batch.input_ids[:,0] == tokenizer.cls_token_id).all()
            mask = batch.attention_mask.bool()
            states = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).last_hidden_state
            pooled['cls'].append(states[:,0].cpu().numpy())
            mean = states.masked_fill(~mask[:,:,None], 0).sum(1) / mask.sum(1,keepdim=True)
            pooled['masked_mean'].append(mean.cpu().numpy())
        values = {k:np.concatenate(v) for k,v in pooled.items()}
        assert all(np.isfinite(v).all() for v in values.values())
        temporary = shard.with_suffix('.tmp')
        with temporary.open('wb') as f:
            np.savez(f, **values)
        temporary.replace(shard)
        print(f'Encoded {end}/{len(examples)} histories', flush=True)

    save(cache/'summary.json',dict(examples_sha256=digest(metadata),
         shards={p.name:digest(p) for p in sorted(cache.glob('*.npz'))}))
    return cache


def publish(reference, run, out):
    """Pair current-state predictions by game and verify the archived probe scores."""
    examples = records(reference/'features/examples.jsonl')
    assert digest(reference/'features/examples.jsonl') == digest(run/'features/examples.jsonl')
    keep = np.array([row['split']=='probe_eval' for row in examples])
    games, owners = np.unique([r['task_id'] for r in examples if r['split']=='probe_eval'], return_inverse=True)
    baselines = ['cls', 'masked_mean']
    candidates = [(run, k) for k in baselines] + [(reference, k) for k in ['step_000000', 'step_006000']]
    metrics, tables, labels = [], {}, {}
    for source, name in candidates:
        measures = {r['probe']:r for r in json.loads((source/'probe_metrics.json').read_text())
                    if r['candidate']==name and r['split']=='probe_eval'}
        sets = []
        for target in ['holding_anything', 'current_receptacle_types']:
            with np.load(source/'probes'/f'{name}__{target}_predictions.npz') as saved:
                truth = saved['y'][keep].astype(bool)
                prediction = saved['logits'][keep]>=0
            if target in labels:
                np.testing.assert_array_equal(truth, labels[target])
            labels[target] = truth
            sets.append((truth, prediction))
        (y_hold, p_hold), (y_loc, p_loc) = sets
        row = dict(candidate=name, states=int(keep.sum()), games=len(games),
                   holding_accuracy=measures['holding_anything']['accuracy'],
                   location_exact_set=measures['current_receptacle_types']['exact_match_accuracy'],
                   location_macro_f1=measures['current_receptacle_types']['macro_f1'])
        metrics.append(row)
        counts = np.column_stack((np.ones(len(owners)), (p_hold==y_hold).all(1),
                                  (p_loc==y_loc).all(1), p_loc & y_loc,
                                  p_loc.astype(int)+y_loc.astype(int)))
        table = np.zeros((len(games), counts.shape[1]))
        np.add.at(table, owners, counts)
        tables[name] = table
        np.testing.assert_allclose(scores(table.sum(0, keepdims=True))[0],
                                   [row[k] for k in ('holding_accuracy','location_exact_set','location_macro_f1')])

    n = len(games)
    weights = np.random.default_rng(42).multinomial(n, np.full(n,1/n), size=2000).astype(float)
    reference_scores = scores(weights @ tables['step_006000'])
    intervals = []
    for name in baselines:
        delta = 100*(scores(weights @ tables[name])-reference_scores)
        observed = 100*(scores(tables[name].sum(0,keepdims=True))-scores(tables['step_006000'].sum(0,keepdims=True)))
        for j, metric in enumerate(('holding_accuracy','location_exact_set','location_macro_f1')):
            lo,hi = np.percentile(delta[:,j],[2.5,97.5])
            intervals.append(dict(candidate=name, reference='step_006000', metric=metric,
                                  delta_pp=observed[0,j], lower_pp=lo, upper_pp=hi))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'comparison.csv',metrics)
    write_csv(out/'paired_game_intervals.csv',intervals)
    shutil.copyfile(run/'probe_metrics.json', out/'direct_probe_metrics.json')
    save(out/'provenance.json', dict(inputs=json.loads((run/'run.json').read_text()),
         fit_recipe=json.loads((run/'summary.json').read_text())['fit_recipe'],
         reference_checkpoint=json.loads((reference/'run.json').read_text())['candidates']['step_006000'],
         reference_probe_metrics_sha256=digest(reference/'probe_metrics.json'),
         raw_feature_summary_sha256=digest(run/'features/summary.json')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, help='Export matched scores and paired game intervals')
    args=parser.parse_args()
    torch.set_num_threads(4)
    cache=extract(args.reference,args.run_dir)
    fit_and_score(args.run_dir, cache)
    if args.out:
        publish(args.reference,args.run_dir,args.out)


if __name__=='__main__':
    main()
