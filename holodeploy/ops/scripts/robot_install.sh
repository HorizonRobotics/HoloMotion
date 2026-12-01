#!/usr/bin/env bash
# Install the runtime built on the dev Thor onto a robot Thor (no internet, no
# compiler on the robot), relayed through this workstation (tar streams; the robot
# never needs credentials for the dev Thor). Non-actuating: copies files only.
#
#   ops/scripts/robot_install.sh <dev_thor> <robot_thor> [step ...]
#   e.g. ops/scripts/robot_install.sh unitree@robot.example.com unitree@robot.example.com
#
# Steps (default: all, in this order)
#   backup   robot: keep the current bin/ as bin.bak-<date> (if any)
#   files    dev Thor -> robot: bin/{holodeploy-rs,holodeploy-guard}, lib/aarch64 (DDS),
#            configs/ ops/ scripts/ docs/ python/
#   venv     workstation -> robot: offline wheels; robot: .venv (onnxruntime-gpu, numpy, ...)
#   models   workstation -> robot: HoloMotion backpack model (sha256 checked on arrival)
#   engines  dev Thor -> robot: TensorRT engine cache (~/.cache/holodeploy/trt)
#   clips    workstation -> robot: ~/holodeploy_data/holomotion_clips/*.npz
#   verify   robot: hashes, binaries, ONNX Runtime providers, clock
#   retarget (optional, not in the default list) workstation -> robot: HoloRetarget sidecar
#            wheels + holoretarget.tgz (thor_bootstrap.sh <dev> retarget-deps); robot:
#            .venv-retarget, ~/hd_deps/holoretarget, Warp kernel cache via --warmup-only
#            (GPU only, non-actuating; ~75 s the first time) -- docs/teleop/holoretarget_sidecar.md
#   collect  (optional) robot, read-only: collection hardware / permission report for
#            holodeploy_runtime.sh's collection stack: groups video + dialout, /dev/v4l/by-id|by-path,
#            /dev/serial/by-id, FTDI latency_timer, `holodeploy-cam list`, collection root writable +
#            free space, NTP. Prints the fixes (udev / sudo); installs nothing
#            (docs/controller/holomotion_orchestration.md §1.2 "Robot setup")
#   clock    (optional) robot clock vs this workstation; prints the sudo command that sets it
#
# Env: THOR_DIR (build dir on the dev Thor, default holodeploy-hm141),
#      ROBOT_DIR (install dir on the robot, default ws/holodeploy),
#      HD_DEPS (workstation deps from thor_bootstrap.sh deps, default /tmp/hd_thor_deps),
#      ROBOT_DEPS (robot deps dir, home-relative, default hd_deps),
#      RETARGET_WARMUP=0 skips the GPU kernel warm-up of the retarget step (busy robot),
#      ROBOT_DATA (robot data dir, home-relative, default holodeploy_data; clips go there).
set -euo pipefail

DEV="${1:?usage: robot_install.sh <dev_thor> <robot_thor> [step ...]}"
ROBOT="${2:?usage: robot_install.sh <dev_thor> <robot_thor> [step ...]}"
shift 2
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(backup files venv models engines clips verify)

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEVDIR="${THOR_DIR:-holodeploy-hm141}"
RDIR="${ROBOT_DIR:-ws/holodeploy}"
DEPS="${HD_DEPS:-/tmp/hd_thor_deps}"
RDEPS="${ROBOT_DEPS:-hd_deps}"
RDATA="${ROBOT_DATA:-holodeploy_data}"
MODEL_REL="models/holomotion_v141_backpack/model_22000.onnx"
MODEL_SHA="d79ccce759ede01f23fe49c1e7178c1e216ec754d33a9f05adadc72d86c45f9d"
ROBOT_WHEELS="numpy==1.26.4 pyyaml pyzmq msgpack onnxruntime-gpu onnx"
RETARGET_WHEELS="numpy==2.5.3 pyzmq==27.2.0 pyyaml==6.0.3 warp-lang==1.12.0 newton==1.0.0 newton-actuators==0.1.1 trimesh==5.1.0 scipy==1.18.1"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10)
# robot side: lowest CPU / IO priority, the robot may be running other stacks
UNPACK="nice -n19 ionice -c3 tar -xf -"

# robot: create a venv even without python3-venv/ensurepip (no sudo): --without-pip, then
# bootstrap pip from the offline pip wheel shipped in the wheel dir.
# usage inside a robot-side script: $MKVENV <dir> <wheel dir> [--system-site-packages]
MKVENV='mkvenv() { d=$1; w=$2; shift 2; [ -x $d/bin/python ] && return 0;
  python3 -m venv "$@" $d 2>/dev/null && return 0; rm -rf $d;
  python3 -m venv --without-pip "$@" $d; pw=$(ls $w/pip-*.whl | tail -1);
  [ -n "$pw" ] || { echo "no pip wheel in $w (python3-venv missing on the robot)" >&2; return 1; };
  $d/bin/python $pw/pip install -q --no-index $pw; echo "venv: $d bootstrapped from $(basename $pw) (no ensurepip)"; }; mkvenv'

relay() {  # relay <dev dir (home-relative)> <robot dir (home-relative)> <paths...>
  local src="$1" dst="$2"
  shift 2
  "${SSH[@]}" "$DEV" "tar -C ~/$src -cf - $*" | "${SSH[@]}" "$ROBOT" "mkdir -p ~/$dst && cd ~/$dst && $UNPACK"
}

push() {  # push <local dir> <robot dir (home-relative)> <paths...>
  local src="$1" dst="$2"
  shift 2
  tar -C "$src" -chf - "$@" | "${SSH[@]}" "$ROBOT" "mkdir -p ~/$dst && cd ~/$dst && $UNPACK"
}

step_backup() {
  "${SSH[@]}" "$ROBOT" "cd ~/$RDIR 2>/dev/null && [ -d bin ] && cp -a bin bin.bak-\$(date +%Y%m%d-%H%M%S) && echo 'backup: bin saved' || echo 'backup: nothing installed yet'"
}

step_files() {
  "${SSH[@]}" "$DEV" "cd ~/$DEVDIR/rust/target/release && test -x holodeploy-rs && test -x holodeploy-guard && test -x holodeploy-collect && test -x holodeploy-hand && test -x holodeploy-cam && test -x holodeploy-retarget-rs" \
    || { echo "files: no release build in $DEV:~/$DEVDIR (run thor_bootstrap.sh build first)" >&2; exit 1; }
  relay "$DEVDIR/rust/target/release" "$RDIR/bin" holodeploy-rs holodeploy-guard holodeploy-collect holodeploy-hand holodeploy-cam holodeploy-retarget-rs
  relay "$DEVDIR/rust/third_party/unitree_sdk2/thirdparty/lib/aarch64" "$RDIR/lib/aarch64" libddsc.so libddsc.so.0 libddscxx.so libddscxx.so.0
  relay "$DEVDIR" "$RDIR" configs ops scripts docs python assets AGENTS.md models/README.md
  # install-specific dirs for holodeploy_runtime.sh (sourced after the host env file)
  printf '%s\n' "# written by robot_install.sh: install-specific dirs (ROBOT_DEPS / ROBOT_DATA)" \
    "export HOLODEPLOY_DATA=\"\$HOME/$RDATA\"" \
    "export HOLORETARGET_ROOT=\"\$HOME/$RDEPS/holoretarget\"" \
    "export HD_COLLECT_ROOT=\"\$HOME/$RDATA/collect\"" \
    | "${SSH[@]}" "$ROBOT" "cat > ~/$RDIR/ops/env/robot.env && cat ~/$RDIR/ops/env/robot.env"
  echo "files: installed"
}

step_venv() {
  [[ -d "$DEPS/wheels" ]] || { echo "venv: $DEPS/wheels missing (ops/scripts/thor_bootstrap.sh <host> deps)" >&2; exit 1; }
  push "$DEPS" "$RDEPS" wheels
  "${SSH[@]}" "$ROBOT" "set -e; cd ~/$RDIR
    $MKVENV .venv ~/$RDEPS/wheels --system-site-packages
    .venv/bin/python -m pip install -q --no-index --find-links ~/$RDEPS/wheels $ROBOT_WHEELS
    .venv/bin/python -m pip install -q --no-index --no-deps --no-build-isolation -e python 2>/dev/null || true
    .venv/bin/python -c 'import onnxruntime as o; print(\"venv: onnxruntime\", o.__version__, o.get_available_providers())' 2>/dev/null"
}

step_models() {
  [[ -f "$ROOT/$MODEL_REL" ]] || { echo "models: $ROOT/$MODEL_REL missing (make models)" >&2; exit 1; }
  push "$ROOT" "$RDIR" "$MODEL_REL"
  local got
  got=$("${SSH[@]}" "$ROBOT" "sha256sum ~/$RDIR/$MODEL_REL | cut -d' ' -f1")
  [[ "$got" == "$MODEL_SHA" ]] || { echo "models: sha256 mismatch on the robot: $got" >&2; exit 1; }
  echo "models: $MODEL_REL sha256 ok"
}

step_engines() {
  if ! "${SSH[@]}" "$DEV" "ls ~/.cache/holodeploy/trt/* >/dev/null 2>&1"; then
    echo "engines: no TensorRT cache on $DEV (run holodeploy-rs model-check there first); skipped"
    return 0
  fi
  relay ".cache/holodeploy/trt" ".cache/holodeploy/trt" .
  echo "engines: TensorRT cache copied"
}

step_clips() {
  push "$HOME/holodeploy_data" "$RDATA" holomotion_clips
  echo "clips: copied"
}

step_verify() {
  "${SSH[@]}" "$ROBOT" "set -e; cd ~/$RDIR && export HOLODEPLOY_ROOT=\$PWD && source ops/env/defaults/thor.env
    echo \"model sha256: \$(sha256sum $MODEL_REL | cut -d' ' -f1)\"
    holodeploy-rs --version; holodeploy-guard --version; for b in holodeploy-collect holodeploy-hand holodeploy-cam holodeploy-retarget-rs; do test -x bin/\$b && echo \"\$b: installed\"; done
    ldd bin/holodeploy-rs | grep -E 'not found|ddsc' || true
    ls ~/.cache/holodeploy/trt 2>/dev/null | head -3 || true
    ls ~/$RDATA/holomotion_clips/
    echo \"clock: \$(date '+%F %T %Z') (NTP synchronized: \$(timedatectl show -p NTPSynchronized --value))\""
}

step_retarget() {
  [[ -d "$DEPS/retarget_wheels" && -f "$DEPS/holoretarget.tgz" ]] \
    || { echo "retarget: run ops/scripts/thor_bootstrap.sh <dev_thor> retarget-deps first" >&2; exit 1; }
  push "$DEPS" "$RDEPS" retarget_wheels holoretarget.tgz
  "${SSH[@]}" "$ROBOT" "set -e; cd ~/$RDIR
    $MKVENV .venv-retarget ~/$RDEPS/retarget_wheels
    .venv-retarget/bin/python -m pip install -q --no-index --find-links ~/$RDEPS/retarget_wheels $RETARGET_WHEELS
    rm -rf ~/$RDEPS/holoretarget && mkdir -p ~/$RDEPS/holoretarget && tar -C ~/$RDEPS/holoretarget -xzf ~/$RDEPS/holoretarget.tgz
    if [ \"${RETARGET_WARMUP:-1}\" = 1 ]; then HOLORETARGET_ROOT=~/$RDEPS/holoretarget nice -n19 .venv-retarget/bin/python -m holodeploy.retarget --warmup-only
    else echo 'retarget: warm-up skipped (RETARGET_WARMUP=0); the first sidecar start compiles ~75 s'; fi"
  echo "retarget: installed (run: HOLORETARGET_ROOT=~/$RDEPS/holoretarget .venv-retarget/bin/python -m holodeploy.retarget)"
}

step_collect() {
  "${SSH[@]}" "$ROBOT" "cd ~/$RDIR 2>/dev/null || cd ~
    echo \"user \$(id -un): groups \$(id -nG)\"
    for g in video dialout; do
      if id -nG | grep -qw \$g; then echo \"group \$g: ok\"; else echo \"group \$g: MISSING -> sudo usermod -aG \$g \$(id -un) (log in again)\"; fi
    done
    for d in /dev/v4l/by-id /dev/v4l/by-path /dev/serial/by-id; do echo \"--- \$d\"; ls -l \$d 2>/dev/null | tail -n +2 | grep . || echo '(none)'; done
    for f in /sys/bus/usb-serial/devices/ttyUSB*/latency_timer; do
      [ -e \$f ] && echo \"\$f: \$(cat \$f) (1 is best; udev rule in docs/controller/holomotion_orchestration.md)\"
    done
    echo '--- holodeploy-cam list'; [ -x bin/holodeploy-cam ] && bin/holodeploy-cam list 2>&1 | head -80 || echo 'bin/holodeploy-cam missing (step files)'
    root=\${HD_COLLECT_ROOT:-/data/holobrain}; d=\$root
    while [ ! -e \$d ]; do d=\$(dirname \$d); done
    if [ -w \$d ]; then echo \"collection root \$root: ok (\$(df -h --output=avail \$d | tail -1 | tr -d ' ') free)\"
    else echo \"collection root \$root: NOT writable -> sudo mkdir -p \$root && sudo chown \$(id -un) \$root (or HD_COLLECT_ROOT=<dir>)\"; fi
    echo \"NTP synchronized: \$(timedatectl show -p NTPSynchronized --value 2>/dev/null || echo unknown)\""
}

step_clock() {
  local t0 r t1
  t0=$(date +%s.%N)
  r=$("${SSH[@]}" "$ROBOT" 'date +%s.%N')
  t1=$(date +%s.%N)
  awk -v a="$t0" -v b="$t1" -v r="$r" 'BEGIN { printf "clock: robot - workstation = %+.3f s (ssh round trip %.3f s)\n", r - (a + b) / 2, b - a }'
  echo "clock: to set it (sudo on the robot): ssh -t $ROBOT \"sudo date -s @\$(date +%s.%N) && sudo hwclock -w\""
  echo "clock: or let the runtime check it: ssh $ROBOT env HOLODEPLOY_REF_TIME=\$(date +%s.%N) bash .../holodeploy_runtime.sh body"
}

for s in "${STEPS[@]}"; do
  echo "=== $s"
  "step_$s"
done
