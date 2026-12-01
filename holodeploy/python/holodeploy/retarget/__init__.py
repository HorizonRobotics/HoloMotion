"""HoloRetarget sidecar (VR teleop V2): PICO skeleton -> GPU retarget -> reference_qpos.

``python -m holodeploy.retarget`` / ``holodeploy-retarget``; see
docs/teleop/holoretarget_sidecar.md. ``wire`` and ``synth`` only need numpy; the GPU backend
(``backend``) needs HoloRetarget + Warp + Newton (Python >= 3.10, CUDA).
"""
