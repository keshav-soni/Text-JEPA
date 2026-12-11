"""Training-only, trajectory-grounded prompts for a single mixed ALFWorld generator/reader."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import json
import os

import numpy as np
from transformers import AutoTokenizer

from data.tokenizer_utils import build_history_string
from decoder_task_io import rows
from generative_alfworld import BASE, DATA, ROOT, Chat, episodes
from state_probe_common import digest
from train_mixed_decoder import load_pools

RUN = ROOT / 'runs/alfworld_mixed_generative'
REFERENCE = ROOT / 'results/alfworld/text-jepa/decoder_tasks/masked_inverse_training'
PREP = RUN / 'training_data'
TASKS = ('reconstruction', 'agent_location', 'holding', 'previous_valid', 'object_location', 'inverse')


def question_text(goal, history, question, inverse):
    if inverse:
        # The action producing the last observation is stored on the penultimate frame.
        previous = [*history[:-2], dict(obs=history[-2]['obs'], action=None)]
        return (build_history_string(goal, previous) + '\nSuccessor observation: ' + history[-1]['obs']
                + '\nWhich single ALFWorld command produced this observation? Output only the command.')
    return build_history_string(goal, history) + '\n' + question + '\nOutput only the short answer.'


def make_inputs():
    PREP.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA/'manifest.json').read_text())
    recipe = json.loads((REFERENCE/'training_summary.json').read_text())['recipe']
    assert digest(DATA/'manifest.json') == recipe['dataset_manifest_sha256']
    for name in ('frames.jsonl.gz', 'inverse_train.jsonl.gz', 'state_train.jsonl.gz'):
        assert digest(DATA/name) == manifest['sha256'][name]
    traces = episodes()['train']
    frames = {r['current']:r for r in rows(DATA/'frames.jsonl.gz') if r['split']=='train'}
    pools = load_pools(DATA, 'train', frames)
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    chat = Chat(tok)
    flat_tmp = PREP/'tokens.tmp'
    offsets, tails, size, counts = [0], [], 0, {}
    def store(prompt, answer, stream):
        nonlocal size
        label = chat.answer(answer)
        assert label and label[-1] == tok.eos_token_id
        seq = np.asarray(prompt + label, dtype='<i4')
        seq.tofile(stream)
        size += len(seq)
        offsets.append(size)
        tails.append(len(label))
    @lru_cache(maxsize=4096)
    def history(tid, t):
        ep = traces[tid]
        return [dict(obs=obs,action=ep.actions[i] if i<t else None) for i,obs in enumerate(ep.observations[:t+1])]
    evidence_checks = 0
    with flat_tmp.open('wb') as stream:
        for task in TASKS:
            count = 0
            texts, answers = [], []
            def flush():
                conversations = [[dict(role='user',content=q)] for q in texts]
                prompts = tok.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False, return_dict=False)
                for ids, answer in zip(prompts, answers,strict=True):
                    store(ids, answer, stream)
                texts.clear()
                answers.clear()
            for q,indices,answer in pools[task]:
                end = frames[indices[-1]]
                tid,t = end['trajectory_id'],end['timestep']
                ep = traces[tid]
                if task=='reconstruction':
                    if t==0:
                        continue  # A reset observation has no preceding action to condition on.
                    assert ep.observations[t] == answer
                    store(chat.prefix(ep,t-1), answer, stream)
                else:
                    steps = history(tid,t)
                    prompt = question_text(ep.goal,steps,q,task=='inverse')
                    if task=='inverse':
                        assert steps[-2]['action']==answer
                        if evidence_checks<64:
                            counterfactual=[*steps[:-2],dict(obs=steps[-2]['obs'],action='__withheld__'),steps[-1]]
                            assert question_text(ep.goal,counterfactual,q,True)==prompt
                            evidence_checks+=1
                    texts.append(prompt)
                    answers.append(answer)
                    if len(texts)==256:
                        flush()
                count+=1
            if texts: flush()
            counts[task]=count
            print(task,count,'examples',flush=True)
    flat_tmp.replace(PREP/'tokens.bin')
    np.save(PREP/'offsets.npy',np.asarray(offsets,dtype=np.int64))
    np.save(PREP/'answer_lengths.npy',np.asarray(tails,dtype=np.int32))
    assert counts['reconstruction']==counts['inverse']==47761 and evidence_checks==64
    provenance=dict(tasks=TASKS,counts=counts,token_count=size,tokenizer=str(BASE),
                    data_manifest_sha256=digest(DATA/'manifest.json'),source_sha256=digest(__file__),
                    reference_projection_sha256=json.loads((REFERENCE/'provenance.json').read_text()).get('projection_sha256'))
    (PREP/'manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__=='__main__':
    make_inputs()
