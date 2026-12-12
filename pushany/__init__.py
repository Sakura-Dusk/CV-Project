"""Installable PushAny contact-selection benchmark and low-level Gymnasium API."""
from gymnasium.envs.registration import register, registry

__version__ = "0.1.0"

if "PushAnyContact-v0" not in registry:
    register(id="PushAnyContact-v0", entry_point="pushany.env:ContactTaskEnv")
if "PushAnyRaw-v0" not in registry:
    register(id="PushAnyRaw-v0", entry_point="pushany_env:PushAnyContactEnv")


def __getattr__(name):
    if name == "ContactDataset":
        from .dataset import ContactDataset
        return ContactDataset
    if name == "ContactTaskEnv":
        from .env import ContactTaskEnv
        return ContactTaskEnv
    raise AttributeError(name)
