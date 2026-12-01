# holodeploy runtime image (multi-target, see images/manifest.json).
#
#   target "dev":     source + models + data are bind-mounted (fast iteration)
#   target "release": source baked in; models still mounted read-only and verified by sha256
#
# TensorRT on Jetson comes from the host JetPack (mounted, like SONIC's deploy image);
# ORT_PIP selects the onnxruntime build (a TensorRT/CUDA-enabled aarch64 wheel on Jetson).
ARG BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04
ARG JP5_BASE_IMAGE=ubuntu:22.04@sha256:5ec03bb3441e8b0bf3b4f9cd4629a1ae763010dc3035bb8da3ae6cf026486401
FROM ${BASE_IMAGE} AS base
ARG DEBIAN_FRONTEND=noninteractive
ARG ORT_PIP=onnxruntime-gpu
ARG EXTRA_PIP_INDEX=
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip git curl ca-certificates tmux rsync iproute2 \
        libgl1 libegl1 libglfw3 libosmesa6 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 MUJOCO_GL=egl
RUN python3 -m venv $VIRTUAL_ENV && pip install --no-cache-dir -U pip wheel
RUN pip install --no-cache-dir ${EXTRA_PIP_INDEX:+--extra-index-url $EXTRA_PIP_INDEX} "${ORT_PIP}" \
        numpy==1.26.4 pyyaml pyzmq msgpack mujoco cyclonedds==0.10.2 opencv-python-headless pytest
# Unitree SDK2 python (DDS LowState/LowCmd)
ARG UNITREE_SDK2_REF=master
RUN git clone --depth 1 -b ${UNITREE_SDK2_REF} https://github.com/unitreerobotics/unitree_sdk2_python /opt/unitree_sdk2_python \
    && pip install --no-cache-dir -e /opt/unitree_sdk2_python
ENV TensorRT_ROOT=/opt/TensorRT LD_LIBRARY_PATH=/opt/TensorRT/lib:${LD_LIBRARY_PATH} \
    HOLODEPLOY_DATA=/data SONIC_MODEL_DIR=/models/sonic_v1_1 \
    SONIC_PLANNER=/models/sonic_planner_v2/planner_sonic.onnx
WORKDIR /workspace

FROM base AS dev
LABEL org.holodeploy.mode="development"
# source is bind-mounted at /workspace; install it editable at container start:
CMD ["bash", "-lc", "pip install -q --no-deps -e /workspace/python && exec sleep infinity"]

FROM base AS release
LABEL org.holodeploy.mode="release"
COPY python/pyproject.toml /workspace/python/
COPY python/holodeploy /workspace/python/holodeploy
COPY configs /workspace/configs
COPY assets /workspace/assets
COPY ops /workspace/ops
RUN pip install --no-cache-dir --no-deps -e /workspace/python
CMD ["bash"]

# JP5: CPU userspace is Jammy/Python 3.10; GPU libraries come exclusively from JP5 host.
# A separate stage avoids installing ORT GPU or a mismatched CUDA/TRT into this image.
FROM ${JP5_BASE_IMAGE} AS orin-jp5
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-venv python3-pip ca-certificates libgomp1 libssl3 libstdc++6 \
    libopenblas0-pthread curl iproute2 procps util-linux \
    && rm -rf /var/lib/apt/lists/*
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 HOLODEPLOY_TRT_BACKEND=native \
    HOLODEPLOY_DATA=/holodeploy/data HOLODEPLOY_TRT_CACHE=/holodeploy/trt \
    XDG_CACHE_HOME=/holodeploy/cache HOME=/holodeploy/home \
    LD_LIBRARY_PATH=/workspace/lib/aarch64:/opt/host-gpu:/host-tegra:/host-cuda/lib64
RUN python3.10 -m venv /opt/venv
COPY images/jp5-requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY python/pyproject.toml /opt/holodeploy/
COPY python/holodeploy /opt/holodeploy/holodeploy
RUN pip install --no-cache-dir --no-deps /opt/holodeploy && rm /tmp/requirements.txt
WORKDIR /workspace
CMD ["bash"]

# JP5 all-in-one teleoperation/collection. The Warp wheel is the CUDA 12.2 build
# already present on this JP5 robot; the public wheel targets a newer CUDA driver.
# Named build context jp5_vendor is prepared read-only by jp5_teleop_prepare.sh.
FROM orin-jp5 AS orin-jp5-teleop
RUN apt-get update && apt-get install -y --no-install-recommends \
    libavcodec58 libavutil56 ffmpeg v4l-utils dbus systemd \
    gstreamer1.0-tools gstreamer1.0-plugins-base libgstreamer-plugins-base1.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir scipy==1.15.3 trimesh==4.6.8 newton==1.0.0 newton-actuators==0.1.1 --no-deps
COPY --from=jp5_vendor /root/miniconda3/envs/holomotion_deploy/lib/python3.10/site-packages/warp /opt/venv/lib/python3.10/site-packages/warp
COPY --from=jp5_vendor /root/miniconda3/envs/holomotion_deploy/lib/python3.10/site-packages/warp_lang-1.12.0.dist-info /opt/venv/lib/python3.10/site-packages/warp_lang-1.12.0.dist-info
COPY --from=jp5_vendor /usr/local/cuda-12.2/compat /opt/warp-cuda/compat
COPY --from=jp5_vendor /opt/holomotion/holoretarget /opt/holoretarget/holoretarget
COPY --from=jp5_vendor /source-image.txt /opt/holoretarget/source-image.txt
# Driver upgrade applies ONLY to the retarget subprocess, not the TRT 8.5 policy.
ENV HOLORETARGET_ROOT=/opt/holoretarget

# Workstation-only cross-link sysroot: export with buildx --output type=local.
FROM orin-jp5-teleop AS orin-jp5-video-dev
RUN apt-get update && apt-get install -y --no-install-recommends libavcodec-dev libavutil-dev \
    && rm -rf /var/lib/apt/lists/*
FROM scratch AS orin-jp5-video-sysroot
COPY --from=orin-jp5-video-dev /usr/include /usr/include
COPY --from=orin-jp5-video-dev /usr/lib/aarch64-linux-gnu /usr/lib/aarch64-linux-gnu
