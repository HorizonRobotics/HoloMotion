"""Training startup and optional rollout checks for FP32 grouped-expert kernels.

The public MBRL recipe enables the startup probe by default.
The full expert-backend rollout comparison has its own optional switch.
Inference and ONNX export do not call these checks."""
import torch


def verify_grouped_mm(device, *, linear=None, require_cuda=True):
    device = torch.device(device)
    if require_cuda and device.type != 'cuda':
        raise ValueError('The production MoE kernel probe requires allocated CUDA')
    if linear is None:
        from holomotion.src.models.layers.moe_layers import _grouped_linear
        linear = _grouped_linear
    # Exactly two active groups and 1022 empty groups, with aligned FP32 sizes.
    # No random draws, policy/optimizer mutation, or precision override.
    x = torch.arange(96,device=device,dtype=torch.float32).reshape(6,16)/100-.4
    w = torch.arange(1024*16*16,device=device,dtype=torch.float32).reshape(1024,16,16).remainder(67)/100-.3
    xa=x.clone().requires_grad_(True);wa=w.clone().requires_grad_(True)
    xb=x.clone().requires_grad_(True);wb=w.clone().requires_grad_(True)
    counts=torch.zeros(1024,device=device,dtype=torch.int32);counts[1]=2;counts[511]=4
    offsets=counts.cumsum(0,dtype=torch.int32)
    actual=linear(xa,wa,offs=offsets)
    expected=torch.cat((xb[:2]@wb[1],xb[2:]@wb[511]),0)
    scale=torch.arange(96,device=device,dtype=torch.float32).reshape(6,16)/97+.1
    actual_grads=torch.autograd.grad((actual*scale).sum(),(xa,wa))
    expected_grads=torch.autograd.grad((expected*scale).sum(),(xb,wb))
    for a,b in [(actual,expected),*zip(actual_grads,expected_grads)]:
        torch.testing.assert_close(a,b)  # PyTorch dtype-default FP32 tolerance.
    return dict(status='passed',device=str(device),dtype='torch.float32',experts=1024,
        nonempty_experts=[1,511],empty_experts=1022,forward_matches_torch_mm=True,
        input_gradient_matches=True,all_expert_gradients_match=True,
        actual_native_grouped_mm=linear.__module__=='holomotion.src.models.layers.moe_layers',
        random_draws=0,precision_changed=False,policy_or_optimizer_modified=False)


def verify_expert_backend(trainer, batch):
    from holomotion.src.models.layers.ops.fp32_grouped_mm import configure_expert_backend
    from holomotion.src.algo.mbrl.runtime.rollout_execution_parity import verify_rollout_execution
    blocks = [m for m in trainer.actor.modules() if hasattr(m, '_compute_with_grouped_mm')]
    old = [getattr(m, 'expert_gemm_backend', 'torch') for m in blocks]
    def select(enabled):
        if enabled is None:
            for m, value in zip(blocks, old):m.expert_gemm_backend = value
        else:
            configure_expert_backend(trainer.actor, 'cublas_fp32' if enabled else 'torch')
    return verify_rollout_execution(trainer, batch, select)
