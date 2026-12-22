"""Models for the Flow → Contact experiments."""

from .flow_contact_model import (
    FlowContactModel,
    FlowContactModelConfig,
    count_trainable_parameters,
)
from .flow_contact_model_final import (
    FlowContactModelFinal,
    FlowContactModelFinalConfig,
    count_trainable_parameters_final,
)

__all__ = [
    "FlowContactModel",
    "FlowContactModelConfig",
    "count_trainable_parameters",
    "FlowContactModelFinal",
    "FlowContactModelFinalConfig",
    "count_trainable_parameters_final",
]
