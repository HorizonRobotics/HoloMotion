#!/usr/bin/env bash
# Content-addressed payload sync to the Orin (or any runtime host), modelled on
# HoloMotion's deployment/runtimes/unitree_v14/sync_runtime.sh. Non-actuating: copies
# files only.
#
#   ops/runtime/sync_payload.sh <ssh-host>        e.g. unitree@robot.example.com
#
# Local: a deterministic tar (sorted names, fixed mtime/owner/mode) of
#   bin/{holodeploy-rs,holodeploy-guard}  lib/<arch>/ (DDS libs)  configs/ ops/ scripts/
#   assets/gaits/ (stand_walk gait library of the HoloMotion controller)
#   assets/robots/unitree_g1/mjcf/*.xml (no meshes: kinematics of `holodeploy calib`)
#   python/holodeploy/ (python: the HoloRetarget sidecar runs from it)
#   models.sha256 (manifest of the model files, NOT the models)  models -> ../../models
#   VERSION (git describe of the source; exported as HD_GIT_REV by the JP5 session)
# named by its sha256. Remote layout (BASE = HOLODEPLOY_PAYLOAD_BASE, default ~/.cache/holodeploy):
#   BASE/payloads/<sha>/   one directory per payload (.payload-sha256 written last)
#   BASE/models/<rel>      shared model files (+ <rel>.sha256 sidecar), uploaded only
#                          when missing or different (the 1.6 GB HoloMotion model)
#   BASE/current           symlink -> payloads/<sha>, switched atomically (rename)
# Same sha already there -> no upload, only the (idempotent) switch. All remote
# mutations hold BASE/.sync.lock. Prints the remote payload root (BASE/current).
#
# Env
#   HOLODEPLOY_SSH           remote command prefix that gets ONE shell command string
#                         (default: ssh -o BatchMode=yes -o ConnectTimeout=5 <host>);
#                         tests use HOLODEPLOY_SSH="bash -c" (local "remote")
#   HOLODEPLOY_PAYLOAD_BASE  remote base dir (default ~/.cache/holodeploy, ~ = remote $HOME)
#   HOLODEPLOY_BIN_DIR       local holodeploy-rs / holodeploy-guard (default rust/target/release;
#                         must be built for the remote arch: aarch64 for the Orin)
#   HOLODEPLOY_LIB_DIR       local DDS libs (default rust/third_party/unitree_sdk2/thirdparty/lib/<arch>)
#   HOLODEPLOY_MODELS        model files (relative to HOLODEPLOY_MODELS_ROOT, default the repo;
#                         space separated; must start with models/) for the manifest
#                         (default: models/holomotion_v141_backpack/model_22000.onnx)
#   HOLODEPLOY_SYNC_NO_SWITCH=true  upload only, leave BASE/current alone
set -euo pipefail

HOST="${1:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE="${HOLODEPLOY_PAYLOAD_BASE:-~/.cache/holodeploy}"
BIN_DIR="${HOLODEPLOY_BIN_DIR:-$ROOT/rust/target/release}"
MODELS="${HOLODEPLOY_MODELS:-models/model_10500.onnx}"
MODELS_ROOT="${HOLODEPLOY_MODELS_ROOT:-$ROOT}"
if [[ -z "${HOLODEPLOY_SSH:-}" && -z "$HOST" ]]; then
  echo "usage: $0 <ssh-host>   (or set HOLODEPLOY_SSH)" >&2
  exit 2
fi

q() {  # single-quote for a POSIX shell
  local v="${1-}"
  printf "'%s'" "${v//\'/\'\\\'\'}"
}

remote() {  # remote <command string> (stdin is forwarded)
  if [[ -n "${HOLODEPLOY_SSH:-}" ]]; then
    # shellcheck disable=SC2086
    $HOLODEPLOY_SSH "$1"
  else
    ssh -o BatchMode=yes -o ConnectTimeout="${HOLODEPLOY_SSH_CONNECT_TIMEOUT:-5}" "$HOST" "$1"
  fi
}

# Remote half: one script, run as `bash -c <script> holodeploy-sync <action> <base> ...`.
read -r -d '' REMOTE_SCRIPT <<'REMOTE' || true
set -euo pipefail
action="$1"
base="$2"
# shellcheck disable=SC2088  # literal "~" from the caller, expanded here
case "$base" in "~") base="$HOME" ;; "~/"*) base="$HOME/${base#\~/}" ;; esac
shift 2
mkdir -p "$base/payloads" "$base/models" "$base/incoming"
lock() { exec 9>"$base/.sync.lock"; flock -w 60 9; }
case "$action" in
  probe)  # probe <sha> [<rel> <sha256> ...]
    sha="$1"; shift
    echo "arch=$(uname -m)"
    if [[ "$(cat "$base/payloads/$sha/.payload-sha256" 2>/dev/null || true)" == "$sha" ]]; then
      echo "payload=present"
    else
      echo "payload=absent"
    fi
    cur="$(readlink "$base/current" 2>/dev/null || true)"
    echo "current=${cur##*/}"
    while [[ $# -ge 2 ]]; do
      if [[ -f "$base/models/$1" && "$(cat "$base/models/$1.sha256" 2>/dev/null || true)" == "$2" ]]; then
        echo "model=ok $1"
      else
        echo "model=missing $1"
      fi
      shift 2
    done
    ;;
  payload)  # payload <sha>; tar on stdin
    sha="$1"
    tmp="$base/incoming/$sha.$$.tar"
    trap 'rm -f "$tmp"' EXIT
    cat >"$tmp"
    got="$(sha256sum "$tmp" | cut -d' ' -f1)"
    [[ "$got" == "$sha" ]] || { echo "payload upload corrupted: sha256 $got != $sha" >&2; exit 1; }
    lock
    if [[ "$(cat "$base/payloads/$sha/.payload-sha256" 2>/dev/null || true)" == "$sha" ]]; then
      echo "payload $sha already present" >&2
      exit 0
    fi
    dir="$base/payloads/$sha.tmp.$$"
    rm -rf "$dir" "$base/payloads/$sha"
    mkdir -p "$dir"
    tar -xf "$tmp" -C "$dir"
    printf '%s\n' "$sha" >"$dir/.payload-sha256"
    mv -T "$dir" "$base/payloads/$sha"
    ;;
  model)  # model <rel> <sha256>; file on stdin
    rel="$1"; sha="$2"
    dst="$base/models/$rel"
    mkdir -p "$(dirname "$dst")"
    tmp="$dst.incoming.$$"
    trap 'rm -f "$tmp"' EXIT
    cat >"$tmp"
    got="$(sha256sum "$tmp" | cut -d' ' -f1)"
    [[ "$got" == "$sha" ]] || { echo "model upload corrupted: $rel sha256 $got != $sha" >&2; exit 1; }
    lock
    mv -f "$tmp" "$dst"
    printf '%s\n' "$sha" >"$dst.sha256"
    ;;
  switch)  # switch <sha>: atomic rename of the `current` symlink
    sha="$1"
    lock
    [[ "$(cat "$base/payloads/$sha/.payload-sha256" 2>/dev/null || true)" == "$sha" ]] ||
      { echo "payload $sha is not complete on the remote" >&2; exit 1; }
    if [[ "$(readlink "$base/current" 2>/dev/null || true)" != "payloads/$sha" ]]; then
      ln -sfn "payloads/$sha" "$base/.current.tmp.$$"
      mv -T "$base/.current.tmp.$$" "$base/current"
    fi
    echo "$base/current"
    ;;
  *) echo "unknown action $action" >&2; exit 2 ;;
esac
REMOTE

remote_action() {  # remote_action <action> <args...>
  local cmd a
  cmd="bash -c $(q "$REMOTE_SCRIPT") holodeploy-sync"
  for a in "$@"; do cmd+=" $(q "$a")"; done
  remote "$cmd"
}

elf_arch() {  # ELF e_machine of a binary -> uname -m name
  case "$(od -An -t u2 -j 18 -N 2 "$1" | tr -d ' ')" in
    62) echo x86_64 ;;
    183) echo aarch64 ;;
    *) echo unknown ;;
  esac
}

sha_cached() {  # sha256 of a (large) file, cached by path + size + inode + mtime (ns)
  local f="$1" key cache="${XDG_CACHE_HOME:-$HOME/.cache}/holodeploy/sha256_cache" line
  key="$(readlink -f "$f") $(stat -L -c '%s %i' "$f") $(date -r "$f" +%s.%N)"
  mkdir -p "$(dirname "$cache")"
  if [[ -f "$cache" ]] && line="$(grep -F -- "$key " "$cache" | tail -1)" && [[ -n "$line" ]]; then
    printf '%s\n' "${line##* }"
    return
  fi
  local s
  s="$(sha256sum "$f" | cut -d' ' -f1)"
  printf '%s %s\n' "$key" "$s" >>"$cache"
  printf '%s\n' "$s"
}

# ------------------------------------------------------------------ stage
for b in holodeploy-rs holodeploy-guard; do
  [[ -x "$BIN_DIR/$b" ]] || { echo "missing $BIN_DIR/$b (build: cd rust && cargo build --release -p hd-app -p hd-guard)" >&2; exit 2; }
done
ARCH="$(elf_arch "$BIN_DIR/holodeploy-rs")"
LIB_DIR="${HOLODEPLOY_LIB_DIR:-$ROOT/rust/third_party/unitree_sdk2/thirdparty/lib/$ARCH}"
STAGE="$(mktemp -d /tmp/holodeploy-payload.XXXXXX)"
ARCHIVE="$STAGE.tar"
trap 'rm -rf "$STAGE" "$ARCHIVE"' EXIT

mkdir -p "$STAGE/bin" "$STAGE/lib/$ARCH"
cp "$BIN_DIR/holodeploy-rs" "$BIN_DIR/holodeploy-guard" "$STAGE/bin/"
# Optional JP5 collection binaries, non-actuating replay checker, voice announcements.
for b in holodeploy-retarget-rs holodeploy-voice; do
  if [[ -x "$BIN_DIR/$b" ]]; then
    [[ "$(elf_arch "$BIN_DIR/$b")" == "$ARCH" ]] || { echo "wrong arch: $b" >&2; exit 2; }
    cp "$BIN_DIR/$b" "$STAGE/bin/"
  fi
done
# Release version for status / episode provenance (HD_GIT_REV); commit when untagged.
git -C "$ROOT" describe --tags --abbrev=12 --match 'v[0-9]*' --always --dirty >"$STAGE/VERSION" 2>/dev/null || : >"$STAGE/VERSION"
[[ ! -f "$BIN_DIR/binaries.sha256" ]] || cp "$BIN_DIR/binaries.sha256" "$STAGE/binaries.sha256"
if [[ -d "$LIB_DIR" ]]; then
  cp -L "$LIB_DIR"/libddsc*.so* "$STAGE/lib/$ARCH/" 2>/dev/null || true
else
  echo "note: no DDS libs at $LIB_DIR (set HOLODEPLOY_LIB_DIR); payload has an empty lib/$ARCH" >&2
fi
compgen -G "$ROOT/assets/robots/unitree_g1/mjcf/*.xml" >/dev/null ||
  { echo "no MJCF in $ROOT/assets/robots/unitree_g1/mjcf (holodeploy calib needs the kinematics)" >&2; exit 2; }
tar -C "$ROOT" --exclude='__pycache__' --exclude='*.pyc' --exclude='ops/env/local.env' -cf - configs ops scripts python assets/gaits \
  $(cd "$ROOT" && ls assets/robots/unitree_g1/mjcf/*.xml) |
  tar -C "$STAGE" -xf -
: >"$STAGE/models.sha256"
MODEL_ARGS=()
UPLOADABLE=()
for rel in $MODELS; do
  [[ "$rel" == models/* && "$rel" != *..* ]] || { echo "model paths must be models/...: $rel" >&2; exit 2; }
  f="$MODELS_ROOT/$rel"
  if [[ ! -f "$f" ]]; then
    echo "missing model $f (make models-holomotion)" >&2
    exit 2
  fi
  s="$(sha_cached "$f")"
  printf '%s  %s\n' "$s" "$rel" >>"$STAGE/models.sha256"
  MODEL_ARGS+=("${rel#models/}" "$s")
  UPLOADABLE+=("$rel")
done
ln -s ../../models "$STAGE/models"
tar --sort=name --mtime='UTC 1970-01-01' --owner=0 --group=0 --numeric-owner \
  --mode='u+rwX,go+rX,go-w' -C "$STAGE" -cf "$ARCHIVE" .
SHA="$(sha256sum "$ARCHIVE" | cut -d' ' -f1)"
echo "payload sha256 $SHA ($(du -h "$ARCHIVE" | cut -f1), binaries $ARCH)" >&2

# ------------------------------------------------------------------ remote
probe="$(remote_action probe "$BASE" "$SHA" "${MODEL_ARGS[@]}")"
remote_arch="$(sed -n 's/^arch=//p' <<<"$probe")"
if [[ "$remote_arch" != "$ARCH" ]]; then
  echo "refusing: binaries are $ARCH but the remote is $remote_arch (build on/for the remote; HOLODEPLOY_BIN_DIR)" >&2
  exit 3
fi
if grep -qx 'payload=present' <<<"$probe"; then
  echo "payload $SHA already on the remote: skipping upload" >&2
else
  echo "uploading payload $SHA" >&2
  remote_action payload "$BASE" "$SHA" <"$ARCHIVE"
fi
i=0
for rel in "${UPLOADABLE[@]}"; do
  s="${MODEL_ARGS[$((i * 2 + 1))]}"
  i=$((i + 1))
  if grep -qxF "model=ok ${rel#models/}" <<<"$probe"; then
    echo "model $rel up to date" >&2
  else
    echo "uploading model $rel ($(du -h "$MODELS_ROOT/$rel" | cut -f1))" >&2
    remote_action model "$BASE" "${rel#models/}" "$s" <"$MODELS_ROOT/$rel"
  fi
done
if [[ "${HOLODEPLOY_SYNC_NO_SWITCH:-false}" == true ]]; then
  echo "HOLODEPLOY_SYNC_NO_SWITCH=true: current left at $(sed -n 's/^current=//p' <<<"$probe")" >&2
  exit 0
fi
remote_action switch "$BASE" "$SHA"
