"""Build a student policy from a recipe or checkpoint configuration."""

from holomotion.src.models.policies.flow.dit import DiTConfig
from holomotion.src.models.policies.flow.dit import JointStateActionDiT


def build_student(contract=None, model_config=None):
    """Construct the architecture recorded in new or legacy checkpoints."""
    values = dict(model_config or {})
    architecture = values.get("architecture", "dit")
    if architecture == "dit":
        values.pop("architecture", None)
        return JointStateActionDiT(contract, DiTConfig(**values))
    if architecture in ("mlp_direct", "mlp_flow"):
        from holomotion.src.models.policies.flow.baselines.mlp import MLPConfig
        from holomotion.src.models.policies.flow.baselines.mlp import MLPTracker
        return MLPTracker(contract, MLPConfig(**values))
    if architecture == "moe_flow":
        from holomotion.src.models.policies.flow.moe_flow.actor import MoEFlowConfig
        from holomotion.src.models.policies.flow.moe_flow.actor import MoEFlowTracker
        return MoEFlowTracker(contract, MoEFlowConfig(**values))
    if architecture == "sparse_moe_flow":
        from holomotion.src.models.policies.flow.moe_flow.sparse import SparseFlowConfig
        from holomotion.src.models.policies.flow.moe_flow.sparse import SparseMoEFlowTracker
        optional = {"prior_encoder", "posterior_uses_full_body"}
        required = SparseFlowConfig.__dataclass_fields__.keys() - optional
        if missing := sorted(required - values.keys()):
            raise ValueError("Sparse checkpoint or recipe lacks explicit fields: " + ", ".join(missing))
        return SparseMoEFlowTracker(contract, SparseFlowConfig(**values))
    raise ValueError(f"Unknown student architecture: {architecture}")
