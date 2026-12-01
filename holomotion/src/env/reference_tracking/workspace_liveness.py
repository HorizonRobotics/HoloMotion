"""Fixed-order FK workspace slots; CPU ownership proof, not a math rewrite."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkspacePlan:
    last_use: tuple[int, ...]
    node_slots: tuple[int, ...]
    slot_count: int


def _last_use(parent):
    parent = tuple(parent)
    if not parent or parent[0] != -1:
        raise ValueError("Expected one root at launch zero")
    last = list(range(len(parent)))
    for child, par in enumerate(parent[1:], 1):
        if type(par) is not int or not 0 <= par < child:
            raise ValueError("Parents must precede children")
        last[par] = max(last[par], child)
    return last


def verify_workspace_slots(parent, slots):
    """Reject every pair whose inclusive producer/consumer lifetimes overlap."""
    last = _last_use(parent)
    if len(slots) != len(last) or any(type(s) is not int or s < 0 for s in slots):
        raise ValueError("Invalid workspace slot mapping")
    for child in range(len(last)):
        for earlier in range(child):
            if child <= last[earlier] and slots[child] == slots[earlier]:
                raise ValueError(
                    f"Nodes {earlier}/{child} overlap at launch {child}; "
                    "parent and child outputs cannot alias within a launch"
                )
    owners = {}
    for child, par in enumerate(parent):
        if par >= 0 and owners.get(slots[par]) != par:
            raise ValueError("A parent slot was overwritten before its consumer")
        owners[slots[child]] = child
    return tuple(last)


def plan_workspace_slots(parent):
    """Color inclusive node live intervals without changing launch order."""
    parent = tuple(parent)
    last = _last_use(parent)
    occupied, slots = {}, []
    for node in range(len(parent)):
        # A node consumed during this launch is still live until it completes.
        occupied = {slot: owner for slot, owner in occupied.items()
                    if last[owner] >= node}
        slot = 0
        while slot in occupied:
            slot += 1
        slots.append(slot)
        occupied[slot] = node
    verify_workspace_slots(parent, slots)
    width = max(sum(birth <= step <= last[birth] for birth in range(len(parent)))
                for step in range(len(parent)))
    if max(slots) + 1 != width:
        raise AssertionError("Greedy interval allocation did not attain live width")
    return WorkspacePlan(tuple(last), tuple(slots), width)
