# Unitree G1 simulation asset

`mjcf/scene_43dof.xml`, `mjcf/g1_29dof_with_hand.xml` and `mjcf/meshes/` are
copied from NVIDIA GR00T-WholeBodyControl
(`gear_sonic/data/robot_model/model_data/g1`, commit a0732b6), which derives
them from Unitree's `unitree_ros` G1 description. This is the scene SONIC uses
for sim-to-sim (joint armature/damping/friction, Dex3 hands). `backpack.STL`
comes from `gear_sonic/data/assets/robot_description/meshes/g1`.
See the upstream licenses (Unitree BSD-3-Clause, GR00T-WholeBodyControl
dual license) before redistribution.
