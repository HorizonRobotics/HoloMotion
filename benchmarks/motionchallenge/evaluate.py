"""Run the upstream MotionChallenge evaluator for HoloMotion-1.5."""

from pathlib import Path

from motion_challenge.runtime.mjwarp_entrypoint import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
