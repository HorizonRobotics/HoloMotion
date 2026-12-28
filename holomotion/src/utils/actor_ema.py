"""Optional policy-weight EMA for Model-Based RL collection and deployment.

The learning Actor and optimizer remain online. Disabled by default; checkpoints
retain both the online state and the independently averaged deployment state.
"""
from copy import deepcopy
from contextlib import contextmanager
import time
import math
import torch


class ActorEMA:
    def __init__(self, actor, decay, *, offload_during_update=False, memory_diagnostic_updates=0):
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not math.isfinite(decay) or not 0 < decay < 1:
            raise ValueError('Actor EMA decay must be finite and in (0,1)')
        if type(offload_during_update) is not bool:
            raise ValueError('EMA offload switch must be boolean')
        if type(memory_diagnostic_updates) is not int or memory_diagnostic_updates < 0:
            raise ValueError('EMA memory diagnostic updates must be nonnegative')
        self.offload_during_update = offload_during_update
        self.memory_diagnostic_updates = memory_diagnostic_updates
        self.last_memory_report = None
        self.memory_observation = None
        self.decay = float(decay)
        self.updates = 0
        self.model = deepcopy(actor).eval().requires_grad_(False)

    @contextmanager
    def actor_update_context(self):
        """Keep the frozen deployment copy off GPU during the learning peak.

        Transfers retain the original dtype and values. No empty_cache(), mixed
        precision, parameter swapping, optimizer changes or RNG calls are used.
        On a failed update leave EMA on CPU, preserving the original exception.
        """
        device = next(self.model.parameters()).device
        if not self.offload_during_update or device.type != 'cuda':
            yield
            return
        record = self.updates < self.memory_diagnostic_updates
        if record:
            before = torch.cuda.memory_allocated(device)
            size = sum(t.numel() * t.element_size() for t in (*self.model.parameters(), *self.model.buffers()))
            started = time.perf_counter()
        self.model.to('cpu')
        if record:
            offload_seconds = time.perf_counter() - started
            after = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        try:
            yield
        except BaseException:
            raise
        else:
            if record:
                peak = torch.cuda.max_memory_allocated(device)
                started = time.perf_counter()
            self.model.to(device)
            if record:
                self.last_memory_report = dict(actor_update=self.updates + 1,
                    ema_tensor_bytes=size, before_offload_allocated=before,
                    after_offload_allocated=after, actor_update_peak_allocated=peak,
                    after_restore_allocated=torch.cuda.memory_allocated(device),
                    offload_seconds=offload_seconds, restore_seconds=time.perf_counter()-started,
                    ema_offloaded_during_update=True, dtype_changed=False)
                self.memory_observation = dict(self.last_memory_report)

    @torch.no_grad()
    def update(self, actor):
        online = actor.state_dict()
        averaged = self.model.state_dict()
        if online.keys() != averaged.keys():
            raise ValueError('Actor EMA state schema changed')
        # BlinkMimic2 averages floating parameters and buffers. Integer buffers
        # retain their exact current value rather than acquiring a float average.
        dst, src = [], []
        for name, target in averaged.items():
            value = online[name].detach()
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError('Actor EMA tensor schema changed: ' + name)
            if self.updates == 0:
                target.copy_(value)
            elif target.is_floating_point() or target.is_complex():
                dst.append(target); src.append(value)
            else:
                target.copy_(value)
        if dst:
            torch._foreach_lerp_(dst, src, 1 - self.decay)
        self.updates += 1

    def metadata(self):
        return dict(enabled=True, decay=self.decay, updates=self.updates,
                    collection_policy='ema', training_policy='online',
                    offload_during_update=self.offload_during_update)

    def restore(self, checkpoint):
        saved = checkpoint.get('actor_ema')
        if not saved or not saved.get('enabled') or saved.get('decay') != self.decay:
            raise ValueError('Model-Based RL continuation Actor EMA configuration differs')
        self.model.load_state_dict(checkpoint['ema_state_dict'], strict=True)
        self.updates = int(saved['updates'])
        if self.updates < 0:
            raise ValueError('Actor EMA update count must be nonnegative')


def actor_ema_from_spec(actor, spec):
    decay = spec.get('actor_ema_decay', 0.0)
    if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not math.isfinite(decay) or not 0 <= decay < 1:
        raise ValueError('actor_ema_decay must be finite and in [0,1)')
    return None if decay == 0 else ActorEMA(actor, decay,
        offload_during_update=spec.get('actor_ema_offload_during_update', True),
        memory_diagnostic_updates=spec.get('actor_ema_memory_diagnostic_updates', 0))
