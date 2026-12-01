"""Explicit C5 catalog ablations and four-frame replay/actor CPU contracts."""
import json
import pytest
import torch
from holomotion.scripts.training import train_supermimic_six_library as entry
from holomotion.src.algo.supermimic.buffer import ReplayBuffer
from holomotion.src.algo.supermimic.transformer import SharedTransformerPolicy

def argv(tmp_path, seven=False):
    names=entry.SIX_LIBRARY_NAMES+(("omnihumo",)if seven else ())
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"async_dataset_groups":[dict(name=n,clip_prefix=n+"::",reset_probability=1/len(names))for n in names]}))
    robot=tmp_path/"robot.urdf";robot.touch()
    result=["--manifest",str(manifest),"--robot-urdf",str(robot),"--output",str(tmp_path/"training")]
    if seven:result+=["--include-omnihumo"]
    return result

@pytest.mark.parametrize("hist,seven",[(8,False),(4,False),(8,True)])
def test_c5_ablation_native_recipe(tmp_path,hist,seven):
    cfg,catalog,_=entry.resolve(argv(tmp_path,seven)+["--hist",str(hist),"--max-vector-steps","60000"])
    assert cfg.hist==hist and cfg.num_envs==4096 and cfg.max_vector_steps==60000
    assert cfg.critic_k2_fma and cfg.physics_sanity_v1
    assert cfg.pi_batch==4096 and cfg.wm_batch==2048 and cfg.wm_batches==10
    assert len(catalog["libraries"])==(7 if seven else 6)
    assert catalog["reset_probability"]==[1/(7 if seven else 6)]*(7 if seven else 6)

def test_seven_manifest_requires_explicit_opt_in(tmp_path):
    values=argv(tmp_path,True)
    with pytest.raises(SystemExit):entry.resolve(values[:-1])

def test_six_manifest_rejects_seven_flag(tmp_path):
    with pytest.raises(SystemExit):entry.resolve(argv(tmp_path)+["--include-omnihumo"])

def test_four_frame_actual_replay_and_actor_shape():
    torch.manual_seed(3)
    replay=ReplayBuffer(8,4,"cpu",mixed_actuators=True,environment_domains=[0,1,0,1])
    replay.size=8
    replay.data["f"][:]=torch.arange(8)[:,None]*4+torch.arange(4)[None]
    replay.data["ep_step"][:]=torch.arange(8)[:,None]
    start,history=replay.sample_starts(64,4)
    assert history["s"].shape[:2]==(64,4)
    assert history["f"].shape==(64,4)
    assert torch.equal(history["f"][:,-1],start["f"])
    assert torch.equal(history["xi"][:,-1],start["xi"])
    assert ((history["f"][:,1:]-history["f"][:,:-1])>=0).all()
    actor=SharedTransformerPolicy(383,292,hist=4,input_representation="heft_style")
    obs=torch.randn(2,4,383);goal=torch.randn(2,292)
    with torch.no_grad():
        action=actor(obs,goal)
        assert action.shape==(2,29) and torch.isfinite(action).all()
        for i in range(10):
            a=actor.rollout_action(obs[:,i%4],goal,fresh=torch.tensor([i==6,False]))
            assert a.shape==(2,29) and torch.isfinite(a).all()
    assert not torch.cuda.is_initialized()
