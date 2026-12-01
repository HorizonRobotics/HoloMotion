"""Grouped async loading preserves dataset mass and measures real exposure."""
import itertools
import json
import time
from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.supermimic.async_reference import AsyncCompactReferences
from holomotion.src.algo.supermimic.official_return_sampler import OfficialReturnSampler, ReturnSamplerConfig
from holomotion.src.algo.supermimic.reference_group_loading import grouped_permutations
from holomotion.src.algo.supermimic.reference_source import SourceReferenceBins
from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES
from holomotion.src.training.h5_dataloader import MotionClipSample


def test_independent_shuffled_passes_have_no_missing_or_replacement_indices():
    groups = ((0, 2), (2, 7), (7, 10))
    rows = list(itertools.islice(grouped_permutations(groups, 3), 90))
    assert rows == list(itertools.islice(grouped_permutations(groups, 3), 90))
    for g, (start, stop) in enumerate(groups):
        stream = rows[g::3]
        n = stop - start
        for at in range(0, len(stream) - n + 1, n):
            assert sorted(stream[at:at+n]) == list(range(start, stop))


@pytest.mark.parametrize('zero_effort', [False, True])
def test_ready_components_keep_equal_group_mass_with_extreme_returns(zero_effort):
    sampler = OfficialReturnSampler(ReturnSamplerConfig(mixture='eligible-components'), 14, 20, 2, 1.0)
    sampler.value.copy_(torch.arange(14) * 1000.)
    sampler.effort.copy_(torch.arange(14).double() if not zero_effort else torch.zeros(14))
    bins = torch.tensor([0,1,2,3,4,5,6,7,8,9,10,11,12,13,13])
    eligible = torch.ones(15, dtype=torch.bool); eligible[-1] = False
    ends = torch.arange(2,15,2)
    before = [x.clone() for x in (sampler.value, sampler.count, sampler.effort)]
    probabilities = sampler.eligible_distribution(bins, eligible, group_ends=ends)
    assert probabilities[-1] == 0 and torch.isfinite(probabilities).all()
    report = sampler.eligible_distribution(bins, eligible, group_ends=ends, diagnostics=True)
    torch.testing.assert_close(torch.tensor(report['dataset_reset_mass']), torch.full((7,),1/7))
    for actual, target in zip(report['dataset_component_mass'], (.5,.4,.1)):
        torch.testing.assert_close(torch.tensor(actual),torch.full((7,),target/7))
    for current, saved in zip((sampler.value, sampler.count, sampler.effort), before):
        torch.testing.assert_close(current, saved, rtol=0, atol=0)
    eligible[0:2] = False
    with pytest.raises(RuntimeError, match='Every dataset group'):
        sampler.eligible_distribution(bins, eligible, group_ends=ends)


class GroupDataset:
    max_frame_length = 64
    def __init__(self, manifest):
        self._manifest_paths = [str(manifest)]
        self.windows = [SimpleNamespace(raw_motion_key=f'g{g}::clip_{i}', start=0, length=64, shard_index=0) for g in range(7) for i in range(4)]
        self.clips = {w.raw_motion_key: dict(start=0,length=64,motion_fps=50.) for w in self.windows}
    def __len__(self): return len(self.windows)
    def set_progress_counter(self, counter): pass
    def close(self): pass
    def __getitem__(self, index):
        name = self.windows[index].raw_motion_key
        p = torch.zeros(64,3); p[:,2] = .8
        q = torch.zeros(64,4); q[:,3] = 1
        if hasattr(self,'_source_read_mask'): self._source_read_mask[index] = 1
        return MotionClipSample(name,name,index,dict(ref_root_pos=p,ref_root_rot=q,ref_dof_pos=torch.zeros(64,29),motion_fps=torch.full((64,1),50.)),64)


class Kinematics:
    def forward(self,p,r,v,w,q,qd): return p[...,None,:],r[...,None,:,:],v[...,None,:],w[...,None,:]


@pytest.mark.parametrize('workers',[0,4])
@pytest.mark.parametrize('prepared_bootstrap',[False,True])
def test_actual_page_bootstrap_and_rotation_preserve_all_seven_groups(tmp_path, workers, prepared_bootstrap):
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(dof_names=G1_JOINT_NAMES,root_quaternion_order='xyzw',async_dataset_groups=[dict(name=f'g{i}',clip_prefix=f'g{i}::',reset_probability=1/7) for i in range(7)])))
    dataset = GroupDataset(manifest)
    source = SourceReferenceBins(dataset)
    assert [g['source_windows'] for g in source.summary()['dataset_groups']] == [4]*7
    prepared = None
    if prepared_bootstrap:
        from holomotion.src.algo.supermimic.reference_pages import PageBatchTransform
        from holomotion.src.training.h5_dataloader import ClipBatch, InfiniteRandomSampler
        transform = PageBatchTransform(dataset, source, 5, 41)
        try:
            first = next(iter(InfiniteRandomSampler(dataset)))
            prepared = transform(ClipBatch.collate_packed([dataset[first]]))
        finally:
            transform.close()
    supply = AsyncCompactReferences(dataset,Kinematics(),'cpu',bank_frames=1024,cache_clips=28,num_envs=7,buffer_steps=2,gamma=.99,goal_stride=5,horizon=24,future_frames=4,seed=3,num_workers=workers,publication='pages',page_preparation='workers',ram_reuse='off',read_ahead='region',return_sampler_mixture='eligible-components',source_index=source,initial_prepared_batch=prepared)
    try:
        all_groups = set(range(7))
        for at in range(3000):
            mask = supply.motion.reset_bin_mask & supply.motion.unique_reset_bins
            bins = supply.motion.bin_global
            groups = torch.bucketize(bins, supply.motion.dataset_group_bin_ends[:-1], right=True)
            assert set(groups[mask].tolist()) == all_groups
            chosen = torch.stack([torch.nonzero(mask & (groups==g))[0,0] for g in range(7)])
            frames = supply.motion.bin_start[chosen]
            supply.record_visits(frames)
            supply.tick(torch.zeros(0,dtype=torch.long))
            if supply.motion._storage_reuses > 0: break
            time.sleep(.001)
        assert supply.motion._storage_reuses > 0
        coverage = supply.coverage(final=True)
        exposure = coverage['dataset_physical_coverage']
        assert len(exposure)==7 and all(g['physical_training_frame_consumptions']>0 and g['unique_physical_training_frames_visited']>0 for g in exposure)
        assert sum(g['physical_training_frame_consumptions'] for g in exposure)==coverage['physical_training_frame_consumptions']
        assert sum(g['unique_physical_training_frames_visited'] for g in exposure)==coverage['unique_physical_training_frames_visited']
        assert not supply.pages.queue.status()['producer_error']
    finally: supply.close()
