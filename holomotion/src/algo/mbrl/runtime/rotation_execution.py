"""World-model rotation fusion and compiled execution, with optional rollout checks.

Reference: fuyichen0725/blinkmimic d264658 rotations.py and train.py.
The state layout, integration, losses, precision and optimizer remain unchanged.
"""
import torch


class WorldModelExecution:
    def __init__(self, model, *, compile_backend='inductor'):
        self.model = model
        self.original_forward = model.forward
        self.compiled_forward = torch.compile(model.forward, backend=compile_backend, dynamic=True)
        self.enabled = False
        self.fit_proof = None

    def select(self, enabled):
        self.enabled = bool(enabled)
        self.model._rotation_elementwise = self.enabled
        self.model.forward = self.compiled_forward if enabled else self.original_forward


def configure_rotation_execution(model, enabled=True, *, compile_backend='inductor'):
    controller = getattr(model, '_rotation_execution', None)
    if controller is None:
        controller = model._rotation_execution = WorldModelExecution(model, compile_backend=compile_backend)
    controller.select(enabled)
    return dict(enabled=bool(enabled),compiled='world model one-step forward/backward',
                fused='3x3 reference rotations inside compiled WM features',precision_changed=False,
                checkpoint_parameter_keys_unchanged=True,full_update_cuda_graph=False)


def verify_world_model_fit(model, batch, criterion):
    """Compare actual autoregressive fitting loss/weight gradients, no update."""
    controller = model._rotation_execution;old = controller.enabled
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    device = next(model.parameters()).device
    devices = [device.index] if device.type == 'cuda' else []
    cpu = torch.random.get_rng_state();cuda = torch.cuda.get_rng_state(device) if devices else None
    maximum = 0.
    try:
        with torch.random.fork_rng(devices=devices):
            for enabled in [False, True]:
                torch.random.set_rng_state(cpu)
                if devices:torch.cuda.set_rng_state(cuda,device)
                controller.select(enabled)
                values = criterion(model,batch);loss = values['loss']
                gradients = torch.autograd.grad(loss,parameters,allow_unused=True)
                if not enabled:
                    expected_loss=loss.detach().cpu().clone()
                    expected=tuple(None if g is None else g.detach().cpu().clone() for g in gradients)
                else:
                    torch.testing.assert_close(loss.detach().cpu(),expected_loss)
                    for a,b in zip(expected,gradients):
                        if (a is None)!=(b is None):raise AssertionError('WM gradient coverage changed')
                        if a is not None:
                            actual=b.detach().cpu();torch.testing.assert_close(actual,a)
                            maximum=max(maximum,float((actual-a).abs().max()))
                del gradients,loss,values
        return dict(passed=True,original_fp32_tolerance=True,optimizer_steps=0,
                    maximum_world_model_gradient_difference=maximum,random_state_preserved=True)
    finally:controller.select(old)


def verify_rotation_rollout(trainer,batch):
    from dataclasses import replace
    from holomotion.src.algo.mbrl.runtime.rollout_execution_parity import verify_rollout_execution
    original=trainer.config;controller=trainer.world_model._rotation_execution;enabled=controller.enabled
    def select(value):
        controller.select(enabled if value is None else value)
        trainer.config=original if value is None else replace(original,compile_rollout_fk=bool(value))
    return verify_rollout_execution(trainer,batch,select)
