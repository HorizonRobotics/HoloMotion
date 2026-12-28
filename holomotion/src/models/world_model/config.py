"""Dynamics architecture and checkpoint-compatible input schema."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class WorldModelConfig:
    """Checkpoint-compatible model schema; native production defaults are resolved upstream."""

    num_actions: int = 29
    policy_hz: int = 50
    context_dim: int = 0
    action_history_steps: int = 2
    hidden_dims: tuple[int, ...] = (512, 512, 512)
    minimum_scale: float = 1e-4
    contact_body_names: tuple[str, ...] = ()
    contact_hidden_dims: tuple[int, ...] = (128, 128)
    contact_loss_weight: float = 1.0
    # New training omits this legacy auxiliary model and its BCE objective.
    # Old contact-bearing checkpoints require an explicit True opt-in.
    contact_prediction_enabled: bool = False
    # Explicit opt-in preserves loading of historical body-frame checkpoints.
    reference_semantics: bool = False
    # Explicit mode keeps historical State70-residual checkpoints unchanged.
    prediction_mode: str = "state_residual"
    simulation_decimation: int = 1
    collection_dynamics_adaptation: bool = False
    collection_mass_body_names: tuple[str, ...] = ()

    def __post_init__(self):
        if self.num_actions != 29 or self.policy_hz != 50:
            raise ValueError(
                "Initial G1 world-model contract is 29 actions at 50 Hz"
            )
        if self.prediction_mode not in ("state_residual", "official_gencoord"):
            raise ValueError("Unknown world-model prediction_mode")
        if (
            type(self.simulation_decimation) is not int
            or self.simulation_decimation < 1
        ):
            raise ValueError(
                "simulation_decimation must be a positive integer"
            )
        if (
            self.prediction_mode == "official_gencoord"
            and self.contact_prediction_enabled
        ):
            raise ValueError(
                "Official GenCoord does not include the legacy contact head"
            )
        if type(self.reference_semantics) is not bool:
            raise ValueError("reference_semantics must be boolean")
        names = tuple(self.collection_mass_body_names)
        if len(set(names)) != len(names) or (
            names and not self.collection_dynamics_adaptation
        ):
            raise ValueError(
                "Mass context requires unique ordered bodies and collection adaptation"
            )
        object.__setattr__(self, "collection_mass_body_names", names)
        expected_context = (
            122 + len(names) if self.collection_dynamics_adaptation else 33
        )
        if self.collection_dynamics_adaptation and (
            not self.reference_semantics
            or self.prediction_mode != "official_gencoord"
        ):
            raise ValueError(
                "Collection dynamics adaptation requires reference GenCoord semantics"
            )
        if self.reference_semantics and self.context_dim != expected_context:
            raise ValueError(
                "Reference semantics require the declared measured physics context"
            )
        if self.context_dim < 0 or self.action_history_steps < 0:
            raise ValueError("Context/history dimensions must be nonnegative")
        if (
            not self.hidden_dims
            or min(self.hidden_dims) < 1
            or self.minimum_scale <= 0
        ):
            raise ValueError(
                "Hidden dimensions and scale floor must be positive"
            )
        if (
            isinstance(self.contact_body_names, str)
            or any(
                not isinstance(name, str) or not name
                for name in self.contact_body_names
            )
            or len(set(self.contact_body_names))
            != len(self.contact_body_names)
        ):
            raise ValueError(
                "Contact bodies must be an explicit unique ordered sequence of names"
            )
        object.__setattr__(
            self, "contact_body_names", tuple(self.contact_body_names)
        )
        if type(self.contact_prediction_enabled) is not bool:
            raise ValueError("contact_prediction_enabled must be boolean")
        if not self.contact_hidden_dims or min(self.contact_hidden_dims) < 1:
            raise ValueError("Contact head hidden dimensions must be positive")
        if (
            not math.isfinite(self.contact_loss_weight)
            or self.contact_loss_weight < 0
            or (
                self.contact_prediction_enabled
                and self.contact_loss_weight == 0
            )
        ):
            raise ValueError(
                "Contact supervised loss weight must be nonnegative; enabled legacy prediction requires positive weight"
            )
