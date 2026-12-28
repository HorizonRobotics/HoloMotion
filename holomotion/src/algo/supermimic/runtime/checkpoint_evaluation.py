"""Run a checkpoint observer without modifying the live trainer or its RNG."""
import subprocess
import sys
from pathlib import Path


def run_checkpoint_evaluation(hook, checkpoint, step, training):
    hook = Path(hook).resolve(strict=True)
    subprocess.run([sys.executable, str(hook), '--checkpoint', str(checkpoint),
                    '--step', str(step), '--training', str(training)], check=True)
