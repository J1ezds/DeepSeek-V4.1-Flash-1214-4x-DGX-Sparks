#!/usr/bin/env bash
# Run on the TP4 coordinator as the owner of both prepared deployments.
# Usage: ./rollback-to-v1.7.sh --target /path/to/prepared-v1.7 [--check | --apply]
# V17_ROOT can supply --target. Use only a trusted checkout with scripts/local.sh.
# The default check reads all four ranks over SSH and checks local idle metrics.
# Pause clients before --apply and keep them paused until the switch completes.
set -euo pipefail
umask 077

usage() { sed -n '2,6s/^# //p' "$0"; }
abort() { printf 'Rollback refused: %s\n' "$*" >&2; exit 1; }
target=${V17_ROOT:-}
mode=
while (( $# )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --target)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { usage >&2; exit 2; }
      target=$2
      shift ;;
    --check|--apply)
      [[ -z "$mode" ]] || { usage >&2; exit 2; }
      mode=$1 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done
[[ -n "$target" ]] || { usage >&2; exit 2; }
readonly mode
[[ ${DRY_RUN:-0} == 0 || "$mode" != --apply ]] || abort "DRY_RUN conflicts with --apply."
old=$(cd -P -- "$target" && pwd)
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ "$old" != "$PWD" && $(git rev-parse --show-toplevel) == "$PWD" &&
   $(git -C "$old" rev-parse --show-toplevel) == "$old" ]] || abort "Expected two distinct repository roots."
git merge-base --is-ancestor bf49b60339be353f8b77ad8e8229f19cfca92c0d HEAD ||
  abort "This checkout must descend from the pinned v1.8 commit."
# v1.8 also descends from upstream v1.7. Accept only the two known v1.7
# commits, allowing the prepared local overlay on the upstream checkout.
case "$(git -C "$old" rev-parse HEAD)" in
  9eff6b871310d5f228394fb43a5c655307252f79|1906c18b90bfbb1101e4206ecb03dbaa1f77c70d) ;;
  *) abort "Target must be upstream v1.7 with local patches or the pinned v1.7 fork. v1.8 is not a rollback target." ;;
esac
[[ -O . && -O "$old" && -x ./stop.sh && -x ./start-switchless.sh && -x "$old/start-switchless.sh" ]] ||
  abort "Use the owner of both prepared deployments and verify the launch scripts."

# Keep the lifecycle lock in this shell, never in a detached supervisor.
unset DSGB10_LOCK_HELD DSGB10_HOME FLEET FLEET_FILE
export TP_RANKS=4 FABRIC_MODE=ring AUTO_DOWNLOAD=0 FORCE_PREPARE=0 REBUILD=0
# shellcheck source=scripts/common.sh
source scripts/common.sh
acquire_lifecycle_lock

# Load each deployment's own site and fleet configuration in an isolated shell.
profile() (
  set -euo pipefail
  cd -- "$1"
  [[ -f scripts/local.sh ]] || abort "Missing scripts/local.sh in $PWD."
  # shellcheck source=scripts/common.sh
  source scripts/common.sh
  load_config
  check_fleet_consistency
  [[ -x "$ENGINE_DIR/frontend/target/release/dsfront" &&
     -x "$ENGINE_DIR/$ENGINE_BUILD_DIR/server/dsgb10_rank" &&
     -x "$ENGINE_DIR/$ENGINE_BUILD_DIR/weights/dsw_load" ]] || abort "Build the frontend and engine in $PWD first."
  [[ $PORT =~ ^[1-9][0-9]{0,4}$ && $PORT -le 65535 ]] || abort "Invalid API port."
  # The patched check_fleet_consistency enforces version-specific bin, log
  # and spill paths on every rank. Reject unpatched or aliased service roots.
  [[ "$SERVICE_ROOT" == "$HOME/dsgb10/service-uncensored-$2" &&
     $(fleet_local "$FLEET_SERVICE_DIR") == "$SERVICE_ROOT" &&
     $(fleet_local "$FLEET_RING_LOCK") == "$HOME/dsgb10/ring.lock" ]] || abort "Unexpected service directory or ring lock."
  printf '%s\n' "$SERVICE_ROOT" "$PORT" "$HF_REPO@$HF_REVISION" "$WORKER" "$WORKER2" "$WORKER3"
  for path in "$FLEET_BIN_DIR" "$FLEET_LOG_DIR" "$(fleet_get RANK0_SPILL)"; do
    realpath -m -- "$(fleet_local "$path")"
  done
)
current=$(profile "$PWD" v18)
previous=$(profile "$old" v17)
mapfile -t active <<<"$current"
mapfile -t backup <<<"$previous"
[[ ${#active[@]} == 9 && ${#backup[@]} == 9 &&
   $(realpath -m -- "${active[0]}") != "$(realpath -m -- "${backup[0]}")" &&
   ${active[2]} == "${backup[2]}" && ${active[3]} == "${backup[3]}" &&
   ${active[4]} == "${backup[4]}" && ${active[5]} == "${backup[5]}" ]] ||
  abort "Expected separate service directories for the same model revision and ring."
for i in 6 7 8; do
  [[ -n ${backup[i]} && ${active[i]} != "${backup[i]}" ]] || abort "Use separate bin, log and spill directories."
done

verify_runtime() {
  local root=$1 port=$2 app pid file
  for app in dsgb10_rank dsfront; do
    file=rank0
    [[ "$app" != dsfront ]] || file=front
    pid=$(pgrep -u "$(id -u)" -x "$app") || abort "No active $app."
    [[ $pid =~ ^[1-9][0-9]*$ && $pid == "$(cat "$root/run/$file.pid")" &&
       $(readlink "/proc/$pid/exe") == "$root/bin/$app" ]] || abort "Unexpected $app process."
  done
  grep -Fqxz -- "127.0.0.1:$port" "/proc/$pid/cmdline" ||
    abort "Configured loopback port does not match the running frontend."
}
verify_idle() {
  verify_runtime "${active[0]}" "${active[1]}"
  curl --noproxy '*' -fsS --max-time 6 "http://127.0.0.1:${active[1]}/metrics" |
    awk '/^tensorfold:requests_(running|waiting) / {
           if ($2 !~ /^0([.]0+)?$/) busy=1
           seen[$1]++
         }
         END {exit (busy || seen["tensorfold:requests_running"] != 1 || seen["tensorfold:requests_waiting"] != 1)}' ||
    abort "Service is busy or metrics are unavailable."
}
for root in "$PWD" "$old"; do
  (cd -- "$root" && DRY_RUN=1 ./start-switchless.sh 9>&-) | grep -E '^  WEIGHTS += ready on all 4 ranks ' ||
    abort "Weights or manifests are incomplete in $root."
done
verify_idle
echo 'Verified idle v1.8 runtime and prepared v1.7 target.'
if [[ "$mode" != --apply ]]; then
  echo 'Check only. Pass --apply after pausing clients to switch versions.'
  exit 0
fi

verify_idle
LOG_KEEP=1000 ./stop.sh 9>&-
if (cd -- "$old" && ./start-switchless.sh 9>&-); then
  verify_runtime "${backup[0]}" "${backup[1]}"
  curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:${backup[1]}/health" | grep -qx ok
  echo 'v1.7 started and healthy.'
else
  echo 'v1.7 start failed. Checking whether v1.8 can restart safely.' >&2
  # A partially started supervisor may still launch ranks. Never start a
  # second service if a process is present or a worker cannot be checked.
  [[ ! -e "${backup[0]}/run/supervisor.pid" && ! -e "${backup[0]}/run/vision.pid" ]] ||
    abort "Inspect the v1.7 supervisor and vision service before restarting."
  for rank in 0 1 2 3; do
    host=local
    if (( rank > 0 )); then host=${active[rank+2]}; fi
    run_on_rank "$rank" "$host" 'pgrep -x "dsfront|dsgb10_rank" >/dev/null; test "$?" -eq 1' ||
      abort "Could not confirm rank $rank is stopped. Inspect both deployments."
  done
  ./start-switchless.sh 9>&-
  verify_runtime "${active[0]}" "${active[1]}"
  echo 'Restarted v1.8 after failed rollback.' >&2
  exit 4
fi
