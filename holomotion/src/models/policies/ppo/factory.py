"""Select a PPO actor wrapper from its saved network configuration."""
from holomotion.src.models.policies.ppo.conditional import PPOCondTFActor
from holomotion.src.models.policies.ppo.transformer import (
    PPOTFActor,
    PPOTFRefRouterActor,
    PPOTFRefRouterSeqActor,
    PPOTFRefRouterV3Actor,
)


def select_actor_wrapper_class(actor_cfg: dict):
    actor_type = str(actor_cfg.get("type", ""))
    use_future_cross_attn = bool(
        actor_cfg.get("use_future_cross_attn", False)
    )
    if actor_type == "ReferenceRoutedGroupedMoETransformerPolicy":
        return PPOCondTFActor if use_future_cross_attn else PPOTFRefRouterActor
    if actor_type == "ReferenceRoutedGroupedMoETransformerPolicyV2":
        if use_future_cross_attn:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV2 does not "
                "support use_future_cross_attn=True."
            )
        return PPOTFRefRouterSeqActor
    if actor_type == "ReferenceRoutedGroupedMoETransformerPolicyV3":
        if use_future_cross_attn:
            raise ValueError(
                "ReferenceRoutedGroupedMoETransformerPolicyV3 does not "
                "support use_future_cross_attn=True."
            )
        return PPOTFRefRouterV3Actor
    if use_future_cross_attn:
        return PPOCondTFActor
    return PPOTFActor
