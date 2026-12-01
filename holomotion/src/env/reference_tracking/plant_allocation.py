"""Allocate a fixed batch across a list of robot/actuator profiles."""
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path


@dataclass
class PlantAllocation:
    profiles: list
    counts: list
    environment_domains: list

    @classmethod
    def read(cls, manifest, environments):
        path = Path(manifest)
        entries = json.loads(path.read_text())["domains"]
        if not entries or not isinstance(entries, list) or environments < 1:
            raise ValueError("Expected a nonempty plant list and a positive environment count")
        if any(not isinstance(e, dict) or "profile" not in e or set(e) - {"profile", "weight"} for e in entries):
            raise ValueError("Each domain takes a profile and an optional weight")
        profiles = [(path.parent / e["profile"]).resolve() for e in entries]
        if len(set(profiles)) != len(profiles):
            raise ValueError("Duplicate robot/actuator profiles")
        specified = ["weight" in e for e in entries]
        if any(specified) and not all(specified):
            raise ValueError("Specify weights for all domains or omit all weights")
        values = [e.get("weight", 1) for e in entries]
        if any(type(x) not in (int, float) for x in values):
            raise ValueError("Weights must be finite nonnegative numbers")
        weights = [Fraction(str(x)) for x in values]
        total = sum(weights)
        if min(weights) < 0 or total <= 0:
            raise ValueError("Weights must be nonnegative with positive total")
        quotas = [environments * w / total for w in weights]
        counts = [int(q) for q in quotas]
        priority = sorted(range(len(entries)), key=lambda i: quotas[i] - counts[i], reverse=True)
        for i in priority[:environments - sum(counts)]:
            counts[i] += 1
        # Round-robin IDs keep the C4 odd/even ordering for equal two-domain runs.
        domains = [i for row in range(max(counts)) for i, count in enumerate(counts) if row < count]
        return cls(profiles, counts, domains)
