English | [简体中文](joystick_replay.zh-CN.md)

# Walk, then replay an offline motion

Use the deployed site's model launcher after its runtime, model pins and reference have passed preflight. The mixed-model test bundle provides `~/ws/holodeploy/mixed-models.sh`; choose `hist8`, `hist64` or `v2` consistently in all four commands.

On the robot, with the fixture, operator and emergency stop ready:

```bash
~/ws/holodeploy/mixed-models.sh hist8 prepare-control
~/ws/holodeploy/mixed-models.sh hist8 preflight
# Terminal A
~/ws/holodeploy/mixed-models.sh hist8 guard
# Terminal B
~/ws/holodeploy/mixed-models.sh hist8 run
```

`prepare-control` releases factory motion support: the gantry must carry the robot before confirming `START`. It starts no guard. The following full preflight must pass. Guard and policy startup also require interactive `START`.

1. Press `start` to stand up; wait for HOLD.
2. Press `R1` to enter joystick mode; wait for the transition to finish. Left stick: forward/backward and strafe. Right stick: turn.
3. Release both sticks and wait until the robot is stable. Press `A` to replay the selected motion from its beginning. A moving or unsettled walker refuses the switch.
4. Press `R1` to return to walking. `B` requests HOLD; `L1` enters damping; `select` or `L2+R2` is emergency stop.

Walking uses the independent shared Transformer. Replay uses the selected 8-frame, 64-frame or v2 tracker. Preflight checks both models; a missing walker is an error. No UTC synchronization is needed for this local offline path.

Stop with the remote first, then stop Terminal B and finally Terminal A. To change the replay model, stop both processes and replace `hist8` consistently.

The experimental `sim_supermimic_heft_walk.yaml` and `sim_holomotion_v2_walk.yaml` test walking with the selected tracker itself. They are separate from the shared-walker operator entry. Forward and turning simulations do not establish all-direction walking: the tested checkpoints have weak backward/strafe response. See the simulation record.
