"""Behavioral checks for staged updates, optimizer continuity and endpoint loading."""
import sys
from pathlib import Path
import copy
import pytest
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import train_proposal_p40 as p
import summarize_proposal_p40 as summary
import json

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Module()
        self.encoder.blocks=nn.ModuleList([nn.Linear(2,2) for _ in range(24)])
        self.encoder.embedding=nn.Linear(2,2)
        self.head=nn.Linear(2,1)

@pytest.mark.parametrize('arm,epoch,depth',[
    ('C',0,0),('C',24,0),('C',25,24),('C',129,24),
    ('G',0,0),('G',24,0),('G',25,4),('G',49,4),
    ('G',50,12),('G',79,12),('G',80,24),('G',129,24)])
def test_epoch_boundaries(arm,epoch,depth):
    assert p.active_blocks(arm,epoch)==list(range(24-depth,24))

@pytest.mark.parametrize('arm,epoch',[('M',0),('G',-1),('G',130),('C',True),('G',25.0)])
def test_invalid_schedule_rejected(arm,epoch):
    with pytest.raises(ValueError):p.active_blocks(arm,epoch)

def test_optimizer_keeps_moments_and_frozen_parameters_do_not_decay():
    torch.manual_seed(11);m=Tiny();opt=p.make_optimizer(m)
    original_ids=[id(x) for g in opt.param_groups for x in g['params']]
    before={n:x.detach().clone() for n,x in m.named_parameters()}
    for epoch in (0,25,50,80):
        previous_head_step=opt.state[m.head.weight]['step'].clone() if m.head.weight in opt.state else torch.tensor(0.)
        prior_steps={id(x):opt.state[x]['step'].clone() for x in m.parameters() if x in opt.state}
        p.configure_stage(m.encoder,'G',epoch)
        active=set(p.active_blocks('G',epoch))
        opt.zero_grad(set_to_none=True)
        loss=sum(x.square().sum() for x in m.parameters() if x.requires_grad)
        loss.backward();opt.step()
        assert [id(x) for g in opt.param_groups for x in g['params']]==original_ids
        assert opt.state[m.head.weight]['step']==previous_head_step+1
        for n,x in m.named_parameters():
            if n.startswith('encoder.embedding.') or (n.startswith('encoder.blocks.') and int(n.split('.')[2]) not in active):
                assert torch.equal(x,before[n]) and x.grad is None and x not in opt.state
            elif n.startswith('encoder.blocks.'):
                assert not torch.equal(x,before[n])
                assert opt.state[x]['step']==prior_steps.get(id(x),torch.tensor(0.))+1
        assert not m.encoder.training

def test_stage_configuration_clears_stale_gradients():
    m=Tiny()
    for x in m.encoder.parameters():x.grad=torch.ones_like(x)
    p.configure_stage(m.encoder,'G',25)
    assert all(x.grad is None for x in m.encoder.parameters())
    assert {int(n.split('.')[1]) for n,x in m.encoder.named_parameters() if x.requires_grad}==set(range(20,24))

def test_complete_adaptation_roundtrip_even_when_current_stage_is_frozen():
    m=Tiny();p.configure_stage(m.encoder,'G',0)
    names=p.adaptation_names(m)
    state={n:t.clone() for n,t in m.state_dict().items() if n in names}
    fresh=Tiny();p.configure_stage(fresh.encoder,'G',0);p.load_adaptation(fresh,state)
    assert all(torch.equal(fresh.state_dict()[n],t) for n,t in state.items())
    partial=copy.copy(state);partial.pop('encoder.blocks.0.weight')
    with pytest.raises(ValueError):p.load_adaptation(fresh,partial)
    extra=copy.copy(state);extra['encoder.embedding.weight']=m.encoder.embedding.weight
    with pytest.raises(ValueError):p.load_adaptation(fresh,extra)

def test_common_recipe_and_cosine_are_identical_and_do_not_restart():
    c=p.run_config('C',19);g=p.run_config('G',19)
    assert {k:v for k,v in c.items() if k not in ('arm','stages')}=={k:v for k,v in g.items() if k not in ('arm','stages')}
    assert p.lr_factor(0)==1 and p.lr_factor(129)==.1
    assert p.lr_factor(24)>p.lr_factor(25)>p.lr_factor(49)>p.lr_factor(50)>p.lr_factor(79)>p.lr_factor(80)

def complete_fixture(tmp_path):
    from proposal_p3_utils import score_points
    rows=[]
    for i in range(522):
        points=[(10+5*j,10) for j in range(10)]
        gt=[(4 if i<11 else 1,point,True,10) for point in points]
        row=score_points(points,gt);row.update(image=i,tissue='Lung');rows.append(row)
    for seed in (19,1):
        for arm in ('C','G'):
            run=tmp_path/f'{arm}_s{seed}';run.mkdir()
            (run/'complete.json').write_text(json.dumps(dict(epochs=130,exit_code=0,last_final_model_equal=True,final_reload_equal=True)))
            (run/'manifest.json').write_text(json.dumps(dict(config=p.run_config(arm,seed),fit=[522],audit=list(range(522)),cohort_sha256='same',weights_sha256='same',input_sha256={'fold1':'same'})))
            (run/'evaluation.json').write_text(json.dumps(rows))
    return tmp_path

def test_summarizer_uses_original_paired_rule_and_rejects_provenance_mismatch(tmp_path):
    root=complete_fixture(tmp_path)
    result=summary.summarize(root)
    assert result['decision']['pass'] is False
    assert result['decision']['details']['19']['delta']==0
    path=root/'G_s1'/'manifest.json';manifest=json.loads(path.read_text());manifest['cohort_sha256']='different';path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='paired provenance'):summary.summarize(root)

def test_summarizer_rejects_partial_or_wrong_epoch_endpoints(tmp_path):
    run=tmp_path/'C_s19';run.mkdir()
    (run/'complete.json').write_text(json.dumps(dict(epochs=81,exit_code=0,last_final_model_equal=True,final_reload_equal=True)))
    with pytest.raises(ValueError,match='endpoint'):summary.summarize(tmp_path)

