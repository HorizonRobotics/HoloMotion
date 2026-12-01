"""Stage the released policy export in Core's verified conversion cache."""

from shutil import copyfile


def convert(_root, _runtime, source, output, _artifacts, _device):
    """Copy the policy export in the format consumed by the batched adapter."""
    copyfile(source, output / "policy.pt")
