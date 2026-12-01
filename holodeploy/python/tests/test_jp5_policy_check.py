"""Shadow readiness diagnostic must refuse writers and foreign controllers."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("version", ["2", "1.5"])
@pytest.mark.parametrize("blueprint", ["on", "off"])
@pytest.mark.parametrize("classification,preflight_rc,expected_rc,preflight_called", [
    ("hal=unitree_hg shadow=false actuating=true guard_mode=process", 0, 4, False),
    ("hal=null shadow=true actuating=false guard_mode=process", 0, 4, False),
    ("hal=unitree_hg shadow=true actuating=false guard_mode=process", 6, 6, True),
])
def test_policy_check_refuses_before_guard(tmp_path, classification, preflight_rc,
                                          expected_rc, preflight_called, blueprint, version):
    calls = tmp_path / "calls"
    fake = tmp_path / "fake-rs"
    fake.write_text(f"#!{sys.executable}\n" +
                    "import json, sys\nfrom pathlib import Path\n" +
                    f"p = Path({str(calls)!r})\n" +
                    "with p.open('a') as out: out.write(sys.argv[1] + '\\n')\n" +
                    "if sys.argv[1] == 'profile-info':\n" +
                    f"    print({classification!r})\n" +
                    "elif sys.argv[1] == 'preflight':\n" +
                    f"    raise SystemExit({preflight_rc})\n" +
                    "else: raise SystemExit(99)\n")
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith('HOLODEPLOY_')}
    env.update(HOLODEPLOY_ROOT=str(ROOT), HOLODEPLOY_STATE_DIR=str(tmp_path / 'state'),
               HOLODEPLOY_LOG_DIR=str(tmp_path / 'logs'), HOLODEPLOY_RS=str(fake),
               HOLODEPLOY_GUARD=str(fake), HOLODEPLOY_RETARGET_PY=sys.executable,
               HOLODEPLOY_OPERATOR_BLUEPRINT=blueprint)
    if version == "1.5":
        env["HOLODEPLOY_OPERATOR_SHADOW_PROFILE"] = (
            "configs/profiles/real_g1_holomotion_1_5_operator_shadow.yaml"
        )
    r = subprocess.run(['bash', str(ROOT / 'ops/runtime/orin_jp5_policy_check.sh')],
                       env=env, capture_output=True, text=True, timeout=10)
    assert r.returncode == expected_rc, r.stdout + r.stderr
    assert calls.read_text().splitlines() == ['profile-info'] + (['preflight'] if preflight_called else [])
    profile = json.loads(next((tmp_path / 'logs').glob('policy-probe-*/shadow.json')).read_text())
    assert profile['hal'] == {'shadow': True, 'release_motion_mode': False}
    assert profile['episode_server']['allow_motion_events'] is False
    sources = profile['sources']['live'] if version == "1.5" else profile['sources']
    assert sources['operator']['blueprint']['enabled'] is (blueprint == 'on')
