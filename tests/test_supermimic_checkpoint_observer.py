"""An explicit checkpoint observer runs separately with an unchanged caller RNG."""
import json
import subprocess

import torch

from holomotion.src.algo.supermimic.checkpoint_evaluation import run_checkpoint_evaluation


def test_hook_process_receives_exact_checkpoint_and_failure_is_not_hidden(tmp_path):
    hook=tmp_path/'hook.py';out=tmp_path/'argv.json'
    hook.write_text('import json,sys\nfrom pathlib import Path\nPath('+repr(str(out))+').write_text(json.dumps(sys.argv[1:]))\n')
    before=torch.random.get_rng_state().clone()
    run_checkpoint_evaluation(hook,tmp_path/'checkpoint.pt',10000,tmp_path/'training')
    assert json.loads(out.read_text())==['--checkpoint',str(tmp_path/'checkpoint.pt'),'--step','10000','--training',str(tmp_path/'training')]
    torch.testing.assert_close(torch.random.get_rng_state(),before,rtol=0,atol=0)
    hook.write_text('raise RuntimeError("evaluation failed")\n')
    import pytest
    with pytest.raises(subprocess.CalledProcessError):
        run_checkpoint_evaluation(hook,tmp_path/'checkpoint.pt',10000,tmp_path/'training')
