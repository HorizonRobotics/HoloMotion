"""Explicit leave-one-library-out declarations, without changing defaults."""
import json
import pytest
from holomotion.scripts.training import train_supermimic_six_library as entry

@pytest.mark.parametrize("excluded", entry.SIX_LIBRARY_NAMES)
def test_explicit_catalog(tmp_path, excluded):
    names = tuple(n for n in entry.SIX_LIBRARY_NAMES if n != excluded)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"async_dataset_groups": [
        {"name": n, "clip_prefix": n + "::", "reset_probability": 1 / 5}
        for n in names
    ]}))
    assert entry.validate_six_library_manifest(path, excluded)["libraries"] == list(names)
    with pytest.raises(ValueError):
        entry.validate_six_library_manifest(path)
    other = next(n for n in entry.SIX_LIBRARY_NAMES if n != excluded)
    with pytest.raises(ValueError):
        entry.validate_six_library_manifest(path, other)
