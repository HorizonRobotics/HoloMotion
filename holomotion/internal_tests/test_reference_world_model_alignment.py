"""Numerical/gradient contracts against the pinned reference, without model weights."""

from holomotion.src.algo.mbrl.world_model.losses import world_model_sequence_loss
from holomotion.src.algo.mbrl.world_model.normalization import fit_world_model_normalizers
import ast,os,types,sys
from pathlib import Path
import pytest
import torch
from torch import nn
from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.models.world_model import WorldModelConfig
from holomotion.src.core.math.quaternion_wxyz import quat_exp
from holomotion.src.models.world_model import heading_so3_dynamics as ref

@pytest.fixture(scope='module')
def oracle():
    root=os.environ.get('SUPERMIMIC_REFERENCE_ROOT')
    if not root:pytest.skip('Set pinned reference root for source-oracle checks')
    root=Path(root)/'supermimic'
    ns={'torch':torch,'nn':nn,'F':torch.nn.functional,'NUM_J':29,'INV_DIM':71,'XI_DIM':33,'AMP_DTYPE':None,'__name__':'reference_oracle'}
    exec(compile((root/'rotations.py').read_text(),str(root/'rotations.py'),'exec'),ns)
    def selected(filename,names):
        tree=ast.parse((root/filename).read_text());body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
        exec(compile(ast.Module(body=body,type_ignores=[]),str(root/filename),'exec'),ns)
    package=types.ModuleType('reference_oracle');package.__path__=[];sys.modules['reference_oracle']=package
    rotations=types.ModuleType('reference_oracle.rotations');rotations.__dict__.update(ns);sys.modules['reference_oracle.rotations']=rotations
    ns['__package__']='reference_oracle'
    selected('mdp.py',{'invariant_features','normalize_xi','unflatten_state','flatten_state'})
    ns['WM_OUT']=70
    selected('networks.py',{'mlp','RunningNorm','run_mlp','WorldModel'})
    return types.SimpleNamespace(**ns)

def data(n=16):
    g=torch.Generator().manual_seed(832)
    s=torch.randn(n,71,generator=g)*.15;s[:,2]+=.8;s[:,3:7]=quat_exp(torch.randn(n,3,generator=g)*.5)
    a=torch.randn(n,29,generator=g)*.2;h=torch.randn(n,2,29,generator=g)*.1
    xi=torch.zeros(n,33);xi[:,0]=torch.linspace(.3,1.2,n);xi[:,1:30]=torch.randn(n,29,generator=g)*.005;xi[:,30:]=torch.randn(n,3,generator=g)*.02
    delta=torch.randn(n,70,generator=g)*.015
    return s,a,h,xi,ref.integrate(s,delta)

def model():return DifferentiableWorldModel(WorldModelConfig(hidden_dims=(32,32),context_dim=33,reference_semantics=True))

def test_reference_features_targets_and_so3_integration(oracle):
    s,a,h,xi,nxt=data();S=oracle.unflatten_state(s);S1=oracle.unflatten_state(nxt)
    torch.testing.assert_close(ref.invariant_features(s),oracle.invariant_features(S),atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(ref.targets(s,nxt),oracle.WorldModel.targets(S,S1),atol=2e-6,rtol=2e-6)
    m=model();up=oracle.WorldModel(hidden=(32,32))
    torch.testing.assert_close(m.features(s,a,h,xi),up.inputs(S,a,oracle.normalize_xi(xi)),atol=2e-6,rtol=2e-6)
    out=ref.integrate(s,ref.targets(s,nxt))
    torch.testing.assert_close(out,nxt,atol=3e-6,rtol=3e-6)
    assert len([x for x in m.dynamics if isinstance(x,nn.LayerNorm)])==2

def test_running_moments_match_reference_two_distinct_collections(oracle):
    s,a,h,xi,nxt=data();m=model();up=oracle.WorldModel(hidden=(32,32))
    for sl in [slice(0,7),slice(7,None)]:
        fit_world_model_normalizers(m,s[sl],a[sl],nxt[sl],h[sl],xi[sl])
        up.in_norm.update(up.inputs(oracle.unflatten_state(s[sl]),a[sl],oracle.normalize_xi(xi[sl])))
        up.out_norm.update(up.targets(oracle.unflatten_state(s[sl]),oracle.unflatten_state(nxt[sl])))
    assert m.normalizer_count.item()==16
    for actual,expected in [(m.input_mean,up.in_norm.mean),(m.input_scale,up.in_norm.std()),(m.delta_mean,up.out_norm.mean),(m.delta_scale,up.out_norm.std())]:
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)

def test_forward_and_actor_input_gradients_match_reference(oracle):
    torch.manual_seed(833);s,a,h,xi,nxt=data();m=model();up=oracle.WorldModel(hidden=(32,32))
    with torch.no_grad():up.net[-1].weight.normal_(std=.02);up.net[-1].bias.normal_(std=.005)
    m.dynamics.load_state_dict(up.net.state_dict())
    x=s.clone().requires_grad_();u=a.clone().requires_grad_();v=xi.clone().requires_grad_()
    ours=m(x,u,h,v);expected=oracle.flatten_state(up.step(oracle.unflatten_state(x),u,oracle.normalize_xi(v)))
    torch.testing.assert_close(ours,expected,atol=3e-6,rtol=3e-6)
    direction=torch.linspace(-.2,.3,71)
    ga=torch.autograd.grad((ours*direction).sum(),(x,u,v),retain_graph=True)
    gb=torch.autograd.grad((expected*direction).sum(),(x,u,v))
    for left,right in zip(ga,gb):torch.testing.assert_close(left,right,atol=2e-5,rtol=3e-5)

def test_multistep_loss_uses_reference_time_sum_and_error_floors(oracle):
    torch.manual_seed(834);s,a,h,xi,_=data(4);m=model();up=oracle.WorldModel(hidden=(32,32))
    m.dynamics.load_state_dict(up.net.state_dict());steps=3
    actions=a[:,None].expand(-1,steps,-1).clone();contexts=xi[:,None].expand(-1,steps,-1)
    states=[s]
    for k in range(steps):states.append(ref.integrate(states[-1],torch.ones(4,70)*.003))
    states=torch.stack(states,1)
    actual=world_model_sequence_loss(m,states,actions,h,contexts=contexts)['loss']
    S=oracle.unflatten_state(s);predictions=[]
    for k in range(steps):S=up.step(S,actions[:,k],oracle.normalize_xi(contexts[:,k]));predictions.append(S)
    stacked=tuple(torch.stack([p[i] for p in predictions],1) for i in range(6))
    std=torch.maximum(up.out_norm.std(),ref.error_floor(s))
    e=(up.state_error(stacked,oracle.unflatten_state(states[:,1:]))/std).square().mean(-1)
    expected=e.sum()/s.shape[0]
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-6)
    assert actual.item()>0
    grad=torch.autograd.grad(actual,m.dynamics[-1].weight)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum()>0

def test_reference_requires_physics_context_and_has_no_contact_parameters():
    s,a,h,xi,_=data();m=model()
    assert not any('contact' in name for name in m.state_dict())
    with pytest.raises(ValueError,match='context'):m(s,a,h)
    # Reference dynamics ignores policy action memory, while the policy can retain it.
    torch.testing.assert_close(m.features(s,a,h,xi),m.features(s,a,h*100,xi))
