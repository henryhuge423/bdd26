"""Fixed paired warmup and progressive encoder unfreezing; fold-1 development only."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from train_proposal_p3 import Proposal as OriginalProposal, Fold, WEIGHT_SHA, DATA_SHA, sha, dump, checkpoint, evaluate
from train_proposal_p21 import select_examples, render_example, match_points
from train_proposal_p19 import effective_batches
from proposal_p3_utils import split_indices, focal_numerator, aggregate, admission, decode_peaks, score_points
from p5_contracts import validate_cohort, TISSUE_SHA

ARMS = ('C', 'G')
STAGES = {'C': ((0, 0), (25, 24)), 'G': ((0, 0), (25, 4), (50, 12), (80, 24))}

def active_blocks(arm, epoch):
    if arm not in ARMS or type(epoch) is not int or not 0 <= epoch < 130:
        raise ValueError('P40 requires C/G and a zero-based epoch in 0..129')
    depth = next(depth for start, depth in reversed(STAGES[arm]) if epoch >= start)
    return list(range(24 - depth, 24))

def lr_factor(epoch):
    active_blocks('C', epoch)
    return .1 + .9 * (1 + math.cos(math.pi * epoch / 129)) / 2

def configure_stage(encoder, arm, epoch):
    blocks = active_blocks(arm, epoch)
    encoder.requires_grad_(False)
    for parameter in encoder.parameters():
        parameter.grad = None
    for block in blocks:
        encoder.blocks[block].requires_grad_(True)
    encoder.eval()
    return blocks

def adaptation_names(model):
    return {name for name, _ in model.named_parameters()
            if name.startswith('head.') or name.startswith('encoder.blocks.')}

def make_optimizer(model):
    # A single optimizer retains moments through every stage. None gradients mean
    # no Adam state allocation and no weight decay for inactive encoder tensors.
    return torch.optim.AdamW([
        dict(params=list(model.head.parameters()), lr=3e-4, initial_lr=3e-4),
        dict(params=list(model.encoder.blocks.parameters()), lr=1e-5, initial_lr=1e-5)
    ], betas=(.9, .999), weight_decay=.01)

def load_adaptation(model, state):
    expected = adaptation_names(model)
    if set(state) != expected:
        raise ValueError('P40 checkpoint must contain the head and all 24 blocks')
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) != set(model.state_dict()) - expected:
        raise ValueError('P40 frozen checkpoint keys mismatch')

def run_config(arm, seed):
    if arm not in ARMS or type(seed) is not int or seed not in (19, 1):
        raise ValueError('P40 requires C/G and seed 19/1')
    return dict(experiment='P40', arm=arm, seed=seed, epochs=130,
        stages=[dict(start_epoch_zero_based=start, depth=depth) for start, depth in STAGES[arm]],
        effective_batch=16, microbatch=4, encoder_lr=1e-5, head_lr=3e-4,
        schedule='global cosine130, no restart', weight_decay=.01, betas=[.9, .999],
        optimizer='one AdamW with persistent head/all24 membership; inactive grad=None',
        input_size=256, target_sigma=1, target_radius=3, augmentation='original',
        data_role='fixed fold1 2134 training / 522 development', checkpoint='last epoch130',
        run_budget_hours=12)

class Proposal(OriginalProposal):
    def __init__(self, weights, arm):
        super().__init__(weights, True)
        self.arm = arm
        configure_stage(self.encoder, arm, 0)

    def adapted_state(self):
        names = adaptation_names(self)
        return {name: value for name, value in self.state_dict().items() if name in names}

def state_hashes(model):
    return {name: hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name, t in model.state_dict().items()}

@torch.no_grad()
def write_examples(model, fold, ids, out, scope, limit):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);model.eval();records=[]
    for i in select_examples(ids,fold.gt,limit):
        x=torch.from_numpy(fold.images[i].copy()).permute(2,0,1).float()[None].cuda()/255
        with torch.autocast('cuda',dtype=torch.bfloat16):prob=model(x).float().sigmoid()[0].cpu().numpy()
        points=decode_peaks(prob);gt=fold.gt[i];pairs=match_points(points,gt)
        row=score_points(points,gt);assert row['matched']==len(pairs)
        name=f'{scope}_{i:04d}.png'
        render_example(fold.images[i],gt,points,out/name,f'P40 {model.arm}: {scope}, image {i}, {fold.tissue[i]}')
        records.append(dict(image=int(i),scope=scope,tissue=str(fold.tissue[i]),gt=gt,points=points,unique_pairs=pairs,score=row,png=name))
    dump(out/'coordinates.json',dict(selection='GT-only deterministic strata',scope=scope,records=records,main_map_only=True))

def train_epoch(model, optimizer, fold, ids, seed, epoch):
    model.train()
    blocks = configure_stage(model.encoder, model.arm, epoch)
    factor = lr_factor(epoch)
    for group in optimizer.param_groups:
        group['lr'] = group['initial_lr'] * factor
    shuffled = np.random.default_rng(np.random.SeedSequence([seed, epoch, 123])).permutation(ids).tolist()
    total_loss = 0.; seen = 0; batch_lengths = []
    precision={}
    handles=[]
    for label,module in [('encoder',model.encoder.blocks[-1].attn.qkv),('head',model.head.out)]:
        handles.append(module.register_forward_hook(lambda m,a,o,label=label:precision.update({label:str(o.dtype)})))
    torch.cuda.synchronize(); started = time.monotonic()
    for selected in effective_batches(shuffled, 16):
        optimizer.zero_grad(set_to_none=True)
        object_count = sum(len(fold.gt[i]) for i in selected)
        step_loss = 0.
        for start in range(0, len(selected), 4):
            x, target, _ = fold.batch(selected[start:start+4], seed, epoch, True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x.cuda()).float()
            assert precision=={'encoder':'torch.bfloat16','head':'torch.bfloat16'}
            loss = focal_numerator(logits, target.cuda()) / max(1, object_count)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite P40 loss')
            loss.backward(); step_loss += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1, error_if_nonfinite=True)
        if any(p.grad is not None for p in model.encoder.parameters() if not p.requires_grad):
            raise AssertionError('inactive encoder received a gradient')
        optimizer.step(); total_loss += step_loss * len(selected); seen += len(selected)
        batch_lengths.append(len(selected))
    torch.cuda.synchronize()
    for handle in handles:handle.remove()
    gradients={str(b):float(model.encoder.blocks[b].attn.qkv.weight.grad.norm()) for b in blocks}
    assert all(math.isfinite(value) and value>0 for value in gradients.values())
    return dict(epoch=epoch+1, epoch_zero_based=epoch, active_blocks=blocks,
        head_lr=optimizer.param_groups[0]['lr'], encoder_lr=optimizer.param_groups[1]['lr'],
        train_loss=total_loss/max(1, seen), training_seconds=time.monotonic()-started,
        images=seen, optimizer_steps=len(batch_lengths), batch_lengths=batch_lengths,
        peak_memory=torch.cuda.max_memory_allocated(), last_gradnorm=float(norm),
        precision=precision, active_qkv_gradient_norms=gradients,
        head_adam_step=int(optimizer.state[model.head.out.weight]['step'].item()),
        block_adam_steps={str(b):int(optimizer.state[model.encoder.blocks[b].attn.qkv.weight]['step'].item()) for b in blocks})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'out'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, choices=[19, 1], required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(); config = run_config(args.arm, args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    started = time.monotonic()
    assert sha(args.weights) == WEIGHT_SHA
    hashes = {name: sha(Path(args.data)/name) for name in DATA_SHA if name.startswith('fold1/')}
    assert hashes == {name: value for name, value in DATA_SHA.items() if name.startswith('fold1/')}
    assert sha(Path(args.data)/'fold1/tissue.npy') == TISSUE_SHA
    fold = Fold(args.data, 1)
    fit, development = split_indices(fold.tissue, [any(g[0]==4 and g[2] for g in row) for row in fold.gt])
    cohort = validate_cohort(fit, development); assert (len(fit), len(development)) == (2134, 522)
    assert torch.__version__ == '2.5.1+cu124' and np.__version__ == '1.23.5'
    assert torch.cuda.is_available(); torch.cuda.set_per_process_memory_fraction(.30)
    model = Proposal(args.weights, args.arm).cuda()
    from nucseg.cellvit import model as source
    assert Path(source.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1]/'src')
    optimizer = make_optimizer(model)
    assert {id(p) for group in optimizer.param_groups for p in group['params']} == {id(p) for n,p in model.named_parameters() if n in adaptation_names(model)}
    dump(out/'manifest.json', dict(config=config, arguments=vars(args), fit=fit, audit=development,
        cohort_sha256=cohort, weights_sha256=WEIGHT_SHA, input_sha256=hashes,
        source=str(Path(source.__file__).resolve()), gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        torch=torch.__version__, numpy=np.__version__))
    epochs = [0, 25, 50, 80] if args.smoke else range(130)
    training_ids = fit[:38] if args.smoke else fit
    stages = []; timings = []
    if args.smoke:
        initial = state_hashes(model); dump(out/'initial_state_hashes.json', initial)
    for epoch in epochs:
        if time.monotonic()-started > 12*3600:
            raise TimeoutError('P40 12-hour run budget exhausted')
        if shutil.disk_usage(out).free < 20<<30:
            raise RuntimeError('P40 disk floor')
        before = state_hashes(model) if args.smoke else None
        row = train_epoch(model, optimizer, fold, training_ids, args.seed, epoch)
        if args.smoke:
            after = state_hashes(model)
            changed = [name for name in before if before[name] != after[name]]
            active = set(row['active_blocks'])
            assert all(n.startswith('head.') or (n.startswith('encoder.blocks.') and int(n.split('.')[2]) in active) for n in changed)
            assert any(n.startswith('head.') for n in changed)
            assert all(any(n.startswith(f'encoder.blocks.{b}.') for n in changed) for b in active)
            assert all(p in optimizer.state for p in model.encoder.blocks[-1].parameters()) if active else not any(p in optimizer.state for p in model.encoder.parameters())
            stages.append(dict(epoch_zero_based=epoch, active_blocks=row['active_blocks'], changed_names=changed,
                state_hashes=after, row=row, frozen_unchanged=True))
        save_started=time.monotonic()
        size=checkpoint(out/'last.pth', dict(model=model.adapted_state(), optimizer=optimizer.state_dict(),
            completed_epoch=epoch+1, active_blocks=row['active_blocks'], config=config,
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))
        row.update(checkpoint_bytes=size, checkpoint_seconds=time.monotonic()-save_started,
            elapsed_seconds=time.monotonic()-started)
        with (out/'loss.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
        dump(out/'status.json', row); print(json.dumps(row), flush=True); timings.append(row)
    checkpoint(out/'final.pth', dict(model=model.adapted_state(), weights_sha256=WEIGHT_SHA,
        completed_epoch=81 if args.smoke else 130, config=config))
    # Compare the actual saved endpoint tensors and strict reloaded predictions.
    model.eval(); x,_,_=fold.batch(fit[:2],args.seed,0,False); x=x.cuda()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): expected=model(x).float().cpu()
    last=torch.load(out/'last.pth',map_location='cpu',weights_only=False)
    final=torch.load(out/'final.pth',map_location='cpu',weights_only=False)
    assert last['config']==final['config']==config
    assert last['completed_epoch']==final['completed_epoch']==(81 if args.smoke else 130)
    assert set(last['model'])==set(final['model']) and all(torch.equal(t,final['model'][n]) for n,t in last['model'].items())
    del last
    fresh=Proposal(args.weights,args.arm).cuda().eval(); load_adaptation(fresh,final['model'])
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): actual=fresh(x).float().cpu()
    assert torch.equal(expected,actual)
    del fresh,final,x; gc.collect();torch.cuda.empty_cache()
    if args.smoke:
        # Fixed worst observed depth rate, shared 12h envelope, 1.5x timing safety.
        estimate=130*(2134/38*max(r['training_seconds'] for r in timings)+max(r['checkpoint_seconds'] for r in timings))+1800
        report=dict(status='PASS', config=config, stages=stages, training_only=True,
            epoch_sequence=[0,25,50,80], sample_images=38, optimizer_tail=6,
            final_reload_equal=True, last_final_model_equal=True,
            estimated_seconds_130=estimate, safety_seconds=1.5*estimate,
            peak_memory=max(r['peak_memory'] for r in timings))
        dump(out/'smoke_measurements.json',report)
        assert 1.5*estimate < 12*3600, estimate
        dump(out/'smoke.json',report)
        write_examples(model,fold,fit[:38],out/'point_examples_smoke','training_acceptance',2)
        return
    dump(out/'fit.json',evaluate(model,fold,fit))
    rows=evaluate(model,fold,development)
    dump(out/'evaluation.json',rows);dump(out/'summary.json',aggregate(rows))
    write_examples(model,fold,development,out/'point_examples_audit','development_final130',8)
    write_examples(model,fold,fit,out/'point_examples_fit','training_final130',4)
    dump(out/'complete.json',dict(epochs=130,exit_code=0,last_final_model_equal=True,
        final_reload_equal=True,elapsed_seconds=time.monotonic()-started))
    print(json.dumps(dict(event='complete',summary=aggregate(rows))),flush=True)

if __name__ == '__main__': main()
