# Install HoloDeploy on Orin JP5 for HoloMotion-1.5

This workflow builds the guarded HoloMotion-1.5 body-tracking deployment from source.
It pins the upstream runtime to the revision in [prepare-orin-source.sh](../../ops/orin/prepare-orin-source.sh)
and uses the 1.5 controller and reference format from this checkout. The target
upstream runtime checkout is a build-time input. There is no dependency on an existing
HoloDeploy installation on the robot.

## Build and install

Supply an upstream runtime Git checkout, an ARM64 JetPack 5 build host with the Rust
toolchain, the official Unitree SDK2 checkout, and TensorRT 8.5.2 headers.
The SDK checkout must contain AgvBmsState_.hpp and the ARM64 SDK2 archive.
Use the matching JetPack 5 runtime image or provision it with the upstream runtime's Orin
build instructions. The image provides system tools and Python. The installed
deployment supplies all HoloDeploy executables.

From the HoloMotion checkout, prepare a new source directory:

    bash holodeploy/ops/orin/prepare-orin-source.sh /path/to/upstream-runtime /path/to/new-source

On the ARM64 build host, run:

    export UNITREE_SDK2_ROOT=/path/to/unitree_sdk2
    export HOLODEPLOY_JP5_HEADERS=/path/to/tensorrt-header-root
    bash holodeploy/ops/orin/build-orin.sh /path/to/new-source
    bash holodeploy/ops/orin/install-orin.sh /path/to/new-source "$HOME/hm15-deployment"

For a remote build host, copy the resulting deployment directory to the robot.
The installer requires a new destination and verifies artifact digests before copying.

## Configure the robot

1. Copy site/operator.env.example to site/operator.env under the deployment.
   Set the control NIC, device discovery name, and JetPack 5 runtime image.
2. Supply policy.onnx and its matching manifest.json in each of models/tracker
   and models/joystick. The tracker is the HoloMotion-1.5 deployment artifact.
   The joystick bundle is the matching locomotion controller. Model SHA-256
   values in the manifests are checked before launch.
3. Save the robot's CPU settings as site/cpu-affinity.json. Generate the plan
   with payload/bin/holodeploy-launcher cpu-isolation-plan site/cpu-affinity.json
   and follow the upstream runtime's CPU and IRQ verification procedure.
   An administrator applies the reviewed host settings and reboots. The
   launcher checks that those settings are effective before the session starts.
   Layout and IRQ identifiers must match the target robot.

## Run a read-only check

From the deployed directory:

    ./holodeploy-teleop --check
    ./holodeploy-teleop --model-check
    ./holodeploy-teleop --shadow

The model check warms both TensorRT engines. The shadow command uses a
non-actuating profile. Connect the Operator headset to the robot's device name
with the -Shadow suffix to check live input. Ctrl-C ends the shadow session.
The device name is independent of the selected motion policy.

The real session is started with ./holodeploy-teleop. It requires the on-site
operator's confirmation and interactive START. The supervisor retains the
control handoff, full preflight, independent guard, and 60 ms watchdog. Initial
motion testing uses supported hardware and the on-site emergency stop.
