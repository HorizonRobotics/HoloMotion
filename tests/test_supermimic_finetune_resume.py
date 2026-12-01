"""CPU contract tests for explicit FT and strict continuation (no GPU claim)."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import textwrap
import pytest
from holomotion.src.algo.supermimic.checkpoint import FORMAT, validate_checkpoint
from holomotion.src.algo.supermimic.learning_rate_schedule import blink_learning_rate

SOURCE="holomotion/src/algo/supermimic/training.py"
def fixture(tmp_path):
    parent=tmp_path/"parent.pt";parent.write_bytes(b"unit fixture; not a real training checkpoint")
    args=dict(reference_storage="eager",physics_sanity_v1=True,actor_fine_experts=0,actor_top_k=0,lr=.0004,optimization_schedule="blink_lr",max_vector_steps=100000,pi_batch=4096,resume=None)
    spec=dict(arguments=args,source_sha256={SOURCE:"a"*64},input_sha256={"motion":"x"},generated_model_sha256="x",schedule={"utd":"2/5"},parameters={"actor":1},actor_observation_dim=383,goal_dim=292,physics={"substeps":4},runtime={k:"fixed"for k in ("torch","mujoco","warp","mujoco_warp","torch_cuda")})
    group={"param_groups":[{"lr":.00012}]}
    bundle=dict(format=FORMAT,specification=spec,schedule=dict(vector_steps=100000,world_updates=39974,actor_updates=39474),opt_wm={"adam":copy.deepcopy(group),"muon":copy.deepcopy(group)},opt_pi={"adam":copy.deepcopy(group),"muon":copy.deepcopy(group)},opt_v=copy.deepcopy(group))
    after=copy.deepcopy(spec);plan=tmp_path/"ft.json"
    after["arguments"].update(resume=str(parent),resume_finetune_manifest=str(plan),lr=.00012,optimization_schedule="constant",max_vector_steps=200000)
    after["source_sha256"][SOURCE]="b"*64
    lr={"adam":[.00012],"muon":[.00012]}
    manifest=dict(format="supermimic_finetune_resume_v1",parent_checkpoint=dict(sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),clock=copy.deepcopy(bundle["schedule"])),target=dict(max_vector_steps=200000,optimization_schedule="constant",lr=.00012),parent_optimizer_learning_rates=dict(opt_wm=lr,opt_pi=lr,opt_v={"":[.00012]}),source_transition=dict(previous=spec["source_sha256"],current=after["source_sha256"],reviewed_changes={SOURCE:dict(before="a"*64,after="b"*64,reason="Reviewed constant-LR branch only")}))
    plan.write_text(json.dumps(manifest));return bundle,after,manifest,plan

def test_explicit_ft_preserves_other_contracts(tmp_path):
    bundle,after,_,_=fixture(tmp_path)
    assert validate_checkpoint(bundle,after) is False
    assert after["finetune_resume"]["target"]["lr"]==.00012

@pytest.mark.parametrize("historical_argument",[False,True])
def test_ft_child_plain_resume_does_not_reapply_parent_manifest(tmp_path,historical_argument):
    bundle,after,_,plan=fixture(tmp_path);validate_checkpoint(bundle,after)
    child=copy.deepcopy(bundle);child["specification"]=copy.deepcopy(after)
    child["schedule"]=dict(vector_steps=110000,world_updates=43974,actor_updates=43474)
    resumed=copy.deepcopy(after);resumed["arguments"]["resume"]="new-child.pt"
    if not historical_argument:resumed["arguments"]["resume_finetune_manifest"]=None
    plan.unlink()
    assert validate_checkpoint(child,resumed) is False
    assert resumed["finetune_resume"]==after["finetune_resume"]

@pytest.mark.parametrize("field,value",[("lr",.0002),("pi_batch",2048)])
def test_ft_child_plain_resume_stays_strict(tmp_path,field,value):
    bundle,after,_,_=fixture(tmp_path);validate_checkpoint(bundle,after)
    child=copy.deepcopy(bundle);child["specification"]=copy.deepcopy(after)
    resumed=copy.deepcopy(after);resumed["arguments"].update(resume="child.pt",resume_finetune_manifest=None);resumed["arguments"][field]=value
    with pytest.raises(ValueError,match="recipe"):validate_checkpoint(child,resumed)

def test_ft_child_rejects_source_change(tmp_path):
    bundle,after,_,_=fixture(tmp_path);validate_checkpoint(bundle,after)
    child=copy.deepcopy(bundle);child["specification"]=copy.deepcopy(after)
    resumed=copy.deepcopy(after);resumed["arguments"].update(resume="child.pt",resume_finetune_manifest=None);resumed["source_sha256"][SOURCE]="c"*64
    with pytest.raises(ValueError,match="source"):validate_checkpoint(child,resumed)

@pytest.mark.parametrize("mutation",["sha","clock","source","rate","batch","model","empty_optimizer"])
def test_explicit_ft_negative_matrix(tmp_path,mutation):
    bundle,after,m,plan=fixture(tmp_path)
    if mutation=="sha":m["parent_checkpoint"]["sha256"]="0"*64
    elif mutation=="clock":m["parent_checkpoint"]["clock"]["vector_steps"]=99999
    elif mutation=="source":
        name="holomotion/src/algo/supermimic/jax_learner.py"
        bundle["specification"]["source_sha256"][name]="a"*64;after["source_sha256"][name]="b"*64
        m["source_transition"]["previous"][name]="a"*64;m["source_transition"]["current"][name]="b"*64
        m["source_transition"]["reviewed_changes"][name]=dict(before="a"*64,after="b"*64,reason="Not an allowed FT source file")
    elif mutation=="rate":after["arguments"]["lr"]=.0003
    elif mutation=="batch":after["arguments"]["pi_batch"]=2048
    elif mutation=="model":after["generated_model_sha256"]="bad"
    elif mutation=="empty_optimizer":bundle["opt_v"]={"param_groups":[]};m["parent_optimizer_learning_rates"]["opt_v"]={"":[]}
    plan.write_text(json.dumps(m))
    with pytest.raises(ValueError):validate_checkpoint(bundle,after)

def test_ordinary_parent_resume_cannot_change_lr(tmp_path):
    bundle,after,_,_=fixture(tmp_path)
    resumed=copy.deepcopy(bundle["specification"]);resumed["arguments"].update(resume="parent.pt",lr=.00012,optimization_schedule="constant")
    with pytest.raises(ValueError,match="recipe"):validate_checkpoint(bundle,resumed)

def test_real_training_rate_block_is_constant_and_matches_parent_floor():
    source=Path(__file__).parents[1]/"holomotion/src/algo/supermimic/training.py"
    text=source.read_text();start=text.index("        rate = args.lr * (");end=text.index("        event = dict(",start)
    block=textwrap.dedent(text[start:end])
    code="def apply(args,schedule,learner):\n"+textwrap.indent(block,"    ")
    namespace={"math":__import__("math"),"__package__":"holomotion.src.algo.supermimic"};exec(compile(code,str(source),"exec"),namespace)
    rates=[];learner=SimpleNamespace(set_learning_rate=rates.append)
    args=SimpleNamespace(lr=.00012,lr_decay_updates=250000,optimization_schedule="constant",max_vector_steps=200000)
    for step in (0,100000,100010,150000,200000):namespace["apply"](args,SimpleNamespace(vector_steps=step,world_updates=step*2//5),learner)
    assert rates==[.00012]*5
    assert blink_learning_rate(100000,100000,.0004)==.00012

def test_native_cli_accepts_reviewed_constant_ft(tmp_path):
    from holomotion.scripts.training import train_supermimic_six_library as entry
    m=tmp_path/"manifest.json"
    m.write_text(json.dumps(dict(async_dataset_groups=[dict(name=n,clip_prefix=n+"::",reset_probability=1/6)for n in entry.SIX_LIBRARY_NAMES])))
    robot=tmp_path/"robot.urdf";robot.touch()
    parent=tmp_path/"parent.pt";parent.touch()
    plan=tmp_path/"ft.json";plan.write_text("{}")
    argv=["--manifest",str(m),"--robot-urdf",str(robot),"--output",str(tmp_path/"output"),"--resume",str(parent),"--resume-finetune-manifest",str(plan),"--max-vector-steps","200000","--optimization-schedule","constant","--lr","0.00012"]
    args,_,_=entry.resolve(argv)
    assert args.max_vector_steps==200000 and args.lr==.00012 and args.optimization_schedule=="constant"
    assert args.resume_finetune_manifest==plan.resolve()
    assert args.num_envs==4096 and args.hist==8 and args.pi_batch==4096 and args.wm_batch==2048 and args.wm_batches==10

@pytest.mark.parametrize("resume,mode",[(False,"constant"),(True,"blink_lr")])
def test_manifest_flag_cannot_silently_apply_without_constant_resume(tmp_path,resume,mode):
    from holomotion.scripts.training import train_supermimic_six_library as entry
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps(dict(async_dataset_groups=[dict(name=n,clip_prefix=n+"::",reset_probability=1/6)for n in entry.SIX_LIBRARY_NAMES])))
    robot=tmp_path/"robot.urdf";robot.touch()
    parent=tmp_path/"parent.pt";parent.touch()
    plan=tmp_path/"ft.json";plan.write_text("{}")
    argv=["--manifest",str(manifest),"--robot-urdf",str(robot),"--output",str(tmp_path/"output"),"--resume-finetune-manifest",str(plan),"--max-vector-steps","200000","--optimization-schedule",mode,"--lr","0.00012"]
    if resume:argv+=["--resume",str(parent)]
    with pytest.raises(SystemExit):entry.resolve(argv)
