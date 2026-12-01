# HoloRetarget assets (vendored for `hd-retarget`)

The Rust retargeter (`rust/crates/hd-retarget`) embeds these two files at compile time
(`asset_root: ""`). They are byte-identical copies from HoloMotion v1.4.1
(`holoretarget/assets/`, holomotion commit `c0ad3a719abf4eeda080889b5b14c754ded4d76e`,
Apache-2.0):

| file | sha256 |
|---|---|
| `unitree_g1/g1_mocap_29dof.xml` | `5fd241ad7d7064efebb3bd064e3a142bb5aad7833972ed31100e3acf654109a7` |
| `target_configs/smplx_to_g1.json` | `b278d63c3949dc12a24c78d70549a237ab5dd885523304fd5f9f9167234f0b8b` |

The MJCF is the Unitree G1 description (BSD 3-Clause, `unitree_g1/LICENSE`). Its
`meshes/*.STL` are not copied: the retargeter only reads the kinematic tree (body
`pos`/`quat`, joint `axis`/`range`).

`scripts/holoretarget_golden.py` checks that the upstream files it runs against have
these hashes, so the golden data and the embedded assets cannot drift apart. When
HoloMotion updates them, copy the new files, update the table and regenerate the golden.
