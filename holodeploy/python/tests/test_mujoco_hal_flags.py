"""``${VAR:-false}`` in a profile expands to the *string* "false"; the MuJoCo HAL
must not treat it as truthy (it used to open the viewer and run realtime)."""

import pytest

from holodeploy.hal.mujoco_sim import _flag


@pytest.mark.parametrize("v,expected", [("false", False), ("False", False), ("0", False), ("", False),
                                        ("off", False), ("true", True), ("1", True), ("yes", True),
                                        (False, False), (True, True), (0, False), (1, True)])
def test_flag_parsing(v, expected):
    assert _flag(v, "viewer") is expected


def test_flag_rejects_garbage():
    with pytest.raises(ValueError):
        _flag("fasle", "viewer")
