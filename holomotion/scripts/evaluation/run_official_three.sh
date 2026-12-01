#!/usr/bin/env bash
set -euo pipefail
policy=$1
output=$2
bench=${HOLOMOTION_BENCHMARK_ROOT:?Set HOLOMOTION_BENCHMARK_ROOT to the benchmark bundle directory}
inputs=${HOLOMOTION_HUMANTRACKER_INPUTS:?Set HOLOMOTION_HUMANTRACKER_INPUTS to the HumanTracker inputs directory}
pkg=$(cd "$(dirname "$0")/../../.." && pwd)
scratch=$(mktemp -d)
prep_pid=
cleanup() {
  if [[ -n $prep_pid ]]; then wait "$prep_pid" || true; fi
  rm -rf -- "$scratch"
}
trap cleanup EXIT
export PYTHONPATH=$pkg PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

scripts=$pkg/holomotion/scripts/evaluation
pipeline=${HOLOMOTION_EVAL_PIPELINE:-1}
case "$pipeline" in 0|1) ;; *) echo "Invalid HOLOMOTION_EVAL_PIPELINE" >&2; exit 2;; esac
prefetch=${HOLOMOTION_EVAL_SEED_PREFETCH:-$pipeline}
case "$prefetch" in 0|1) ;; *) echo "Invalid HOLOMOTION_EVAL_SEED_PREFETCH" >&2; exit 2;; esac
p=$scratch/motionchallenge
model=$p/mc-model
seed_archive="$bench/motionchallenge/seed/original/52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a/g1.tar.gz"
seed_inputs="$bench/motionchallenge/seed/prepared/289a3c3bb3890f12acfbe8f2fe018c9bd1c1772623418e010e7c1336d7cc635f"
stamp() {
  printf '%s %s\n' "$(date +%s.%N)" "$1" >> "$output/phase-times.txt"
}
ht_run() (
  stamp ht_setup_begin
  h=2443d63710b83ca65417ea50a2830919f97438186050077e385c145be576bf2f
  cp "$bench/humantracker/runtime/$h.tar.gz" "$scratch/ht.tgz"
  stamp ht_archive_read_end
  echo "$h  $scratch/ht.tgz" | sha256sum -c -
  tar -xzf "$scratch/ht.tgz" -C "$scratch"
  stamp ht_extract_end
  repo=$scratch/ht-pinned
  envdir=$repo/thirdparty/sim2real/.venv
  base=$(conda info --base)/envs/holomotion_train/bin/python
  "$base" -m venv --system-site-packages "$envdir"
  py="$envdir/bin/python"
  site=$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
  cp -r "$scratch"/protocol-env/lib/python3.11/site-packages/mujoco* "$site/"
  printf '%s\n' "$repo/thirdparty/sim2real" "$scratch/official" > "$site/benchmark-deps.pth"
  # Scratch staging keeps official FK caches and repeated clip reads off FUSE.
  stamp ht_motion_read_begin
  data=$scratch/motions
  src="$inputs/dataset-e93959fe6d898fbe91da0e9000cffd5c71c2c5f0/motions"
  if [[ $pipeline == 1 ]]; then
    "$py" "$scripts/benchmark_copy.py" humantracker "$src" "$data"
  else
    cp -r "$src" "$data"
  fi
  export HOLOMOTION_EVAL_HT_LONGEST_FIRST=${HOLOMOTION_EVAL_HT_LONGEST_FIRST:-$pipeline}
  stamp ht_eval_begin
  "$py" -m holomotion.scripts.evaluation.eval_reference_policy official humantracker --source "$repo" --data "$data" --reward "$inputs/humanscore/f1bec3c1a6f8596bda0b5aa2891a8c8e3b90d7f24c1f3eb7068ac760393adca0/best.pt" --checkpoint "$policy" --prepared-references --trace-policy-step --output "$scratch/ht-result"
  stamp ht_eval_end
  mkdir "$output/humantracker"
  cp "$scratch/ht-result/"{result,benchmark_inputs}.json "$output/humantracker/"
  stamp ht_write_end
)
mc_prepare() (
  stamp mc_setup_begin
  mkdir -p "$p"
  archive="$bench/motionchallenge/runtime/20261121/mc-locked-linux.tar.zst"
  echo "1a5b9597ef4acab57247712d0829c45ee6a68621713ea01e0ac07e270024cb03  $archive" | sha256sum -c -
  stamp mc_archive_hash_end
  tar --zstd -xf "$archive" -C "$p"
  stamp mc_extract_end
  export PYTHONPATH="$pkg:$model/MotionChallenge-Core/src" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  export WARP_CACHE_PATH="$p/warp-cache"
  ln -sfn "$p/py312/bin/python" "$model/.venv/bin/python"
  sed -i "s|^home = .*|home = $p/py312/bin|" "$model/.venv/pyvenv.cfg"
  printf '%s\n' "$model/MotionChallenge-Core/src" > "$model/.venv/lib/python3.12/site-packages/__editable__.motionchallenge_core-0.2.0.pth"
  if ! "$model/.venv/bin/python" -c 'import torch;print(torch.ones(1,device="cuda").item())'; then
    echo "Selecting pinned CUDA 12 builds of the same Torch and Warp releases"
    mv "$model/.venv" "$p/locked-packages"
    shared="$bench/motionchallenge/runtime/20261121/native-cu12"
    cp "$shared/packages.tar" "$p/"
    stamp mc_native_package_read_end
    echo "46cd2006266ea3c683dcd69a91b8fa7c8400341e82ac9233d8e40c068e04390e  $p/packages.tar" | sha256sum -c -
    mkdir "$p/conda-archives"
    tar -xf "$p/packages.tar" -C "$p/conda-archives"
    rm "$p/packages.tar"
    sed "s|https://prefix.dev/conda-forge|file://$p/conda-archives|" "$(dirname "$0")/motionchallenge_fast/native-conda.lock" > "$p/conda.lock"
    dest="$p/native"
    CONDA_PKGS_DIRS="$p/conda-cache" CONDA_NO_PLUGINS=true CONDA_SOLVER=classic CONDA_OFFLINE=true conda create --offline --no-default-packages -y -p "$dest" --file "$p/conda.lock"
    ln -s "$dest" "$model/.venv"
    test -x "$model/.venv/bin/python"
    site=$("$model/.venv/bin/python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
    printf '%s\n' "$model/MotionChallenge-Core/src" "$p/locked-packages/lib/python3.12/site-packages" >"$site/mc-protocol.pth"
  fi
  py="$model/.venv/bin/python"
  "$py" - <<'CHECK'
import importlib.metadata as m, torch, warp as wp
versions={k:m.version(k) for k in ("torch","warp-lang","mujoco","mujoco-warp")}
print(versions,flush=True)
assert versions=={"torch":"2.14.1","warp-lang":"1.18.0","mujoco":"3.11.0","mujoco-warp":"3.11.0"}
assert torch.ones(1,device="cuda").item()==1
wp.init();x=wp.zeros(1,device="cuda");x.fill_(1.);assert x.numpy()[0]==1
CHECK
  stamp mc_setup_end
  if [[ $prefetch == 1 ]]; then
    # Read SEED inputs while HumanTracker is using its private local motion set.
    cp "$seed_archive" "$p/g1.tar.gz"
    stamp seed_archive_read_end
    "$py" - "$seed_inputs" "$p/seed-cache/prepared" "$model" <<'STAGE'
from pathlib import Path
import sys
from holomotion.scripts.evaluation.seed_prepared_cache import stage
stage(*(Path(arg) for arg in sys.argv[1:]))
STAGE
    stamp seed_pose_stage_end
  fi
)

if [[ $pipeline == 1 ]]; then
  mc_prepare & prep_pid=$!
  ht_run
  wait "$prep_pid"
  prep_pid=
else
  ht_run
  mc_prepare
fi
export PYTHONPATH="$pkg:$model/MotionChallenge-Core/src"
export UV_NO_SYNC=1
export UV_OFFLINE=1 UV_PYTHON="$p/py312/bin/python" WARP_CACHE_PATH="$p/warp-cache"
for profile in lafan-ordered seed-ordered; do
  suite=${profile%-ordered}
  case "$suite" in
    lafan)
      data="$bench/motionchallenge/lafan/original/ce1572906efe6157840e8474d5a0d7aa87481e74"
      extra=()
      ;;
    seed)
      data=$seed_archive
      extra=(--prepared-source "$seed_inputs")
      if [[ $prefetch == 1 ]]; then
        data=$p/g1.tar.gz
        extra=()
      fi
      ;;
    *) exit 2 ;;
  esac
  publish_root=
  if [[ $pipeline == 1 ]]; then
    publish_root=$(realpath -m "$output/$profile")
  fi
  stamp "${suite}_eval_begin"
  HOLOMOTION_THREE_PUBLISH_ROOT="$publish_root" "$p/mc-model/.venv/bin/python" -m holomotion.scripts.evaluation.eval_reference_policy official "motionchallenge-$suite" --source "$p/mc-model" --data "$data" --cache "$p/$suite-cache" --checkpoint "$policy" --output "$scratch/$profile" --device cuda:0 --verify-jobs 12 --local-ordered-physics "${extra[@]}" "${@:3}"
  stamp "${suite}_eval_end"
  if [[ $pipeline == 0 ]]; then
    cp -r "$scratch/$profile" "$output/$profile"
  fi
  stamp "${suite}_write_end"
done
