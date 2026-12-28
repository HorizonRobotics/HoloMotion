"""Read the cached native observation snapshot for a learner."""
from holomotion.src.core.representation.observation_snapshot import pack_actor_snapshot


def native_actor_inputs_from_snapshot(env, contract, *, proprio_only=False):
    return pack_actor_snapshot(getattr(env.lifecycle, "last_snapshot", None),
                               contract, env.num_envs, proprio_only=proprio_only)
