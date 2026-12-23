#!/usr/bin/env bash
# Run on the TP4 coordinator as the user running v1.7. The target must be a
# trusted, already prepared v1.6 checkout with its own scripts/local.sh.
# Usage: ./rollback-to-v1.6.sh --target /path/to/v1.6 [--check | --apply]
# V16_ROOT can supply --target. The default preflight checks all four ranks via SSH.
# Only --apply stops the service. Keep clients paused until the switch completes.
set -euo pipefail
umask 077

usage() { sed -n '2,6s/^# //p' "$0"; }
abort() { printf 'Rollback refused: %s\n' "$*" >&2; exit 1; }
target=${V16_ROOT:-}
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
git merge-base --is-ancestor 9eff6b871310d5f228394fb43a5c655307252f79 HEAD ||
  abort "This checkout must descend from the pinned v1.7 commit."
[[ $(git -C "$old" rev-parse HEAD) == b338f887fa36a5d562d135f04c4b956a63e9d636 ]] ||
  abort "Target HEAD does not match the pinned v1.6 commit."
[[ -O . && -O "$old" && -x ./stop.sh && -x "$old/start-switchless.sh" ]] ||
  abort "Use the owner of both prepared deployments."
engine=ds41f-4xgx10-switchless
[[ -x "$old/$engine/frontend/target/release/dsfront" && -x "$old/$engine/engine/build/server/dsgb10_rank" ]] ||
  abort "Build the v1.6 frontend and engine before switching."

# Keep each deployment's site configuration in its own shell.
unset DSGB10_LOCK_HELD DSGB10_HOME FLEET FLEET_FILE
export TP_RANKS=4 FABRIC_MODE=ring AUTO_DOWNLOAD=0 FORCE_PREPARE=0
# shellcheck source=scripts/common.sh
source scripts/common.sh
acquire_lifecycle_lock
profile() (
  set -euo pipefail
  cd -- "$1"
  [[ -f scripts/local.sh ]] || abort "Missing site configuration in $PWD."
  # shellcheck source=scripts/common.sh
  source scripts/common.sh
  load_config
  check_fleet_consistency
  FLEET="$FLEET_FILE"
  # shellcheck source=ds41f-4xgx10-switchless/engine/server/fleet.sh
  source "$ENGINE_DIR/engine/server/fleet.sh"
  fleet_load "$FLEET_FILE"
  [[ $PORT =~ ^[1-9][0-9]{0,4}$ && $PORT -le 65535 ]] || abort "Invalid API port."
  [[ $(fleet_local "$FLEET_RING_LOCK") == "$HOME/dsgb10/ring.lock" ]] || abort "Unexpected ring lock."
  printf '%s\n' "$(fleet_local "$FLEET_SERVICE_DIR")" "$PORT" "$HF_REPO@$HF_REVISION" "$WORKER,$WORKER2,$WORKER3"
  for rank in 0 1 2 3; do fleet_get "RANK${rank}_SPILL"; done
)
current=$(profile "$PWD")
previous=$(profile "$old")
mapfile -t active <<<"$current"
mapfile -t backup <<<"$previous"
[[ ${#active[@]} == 8 && ${#backup[@]} == 8 && ${active[0]} != "${backup[0]}" &&
   ${active[2]} == "${backup[2]}" && ${active[3]} == "${backup[3]}" ]] ||
  abort "Expected separate service directories for the same model revision and ring."
for i in 4 5 6 7; do
  [[ -n ${backup[i]} && ${active[i]} != "${backup[i]}" ]] || abort "Use separate per-rank spill directories."
done

verify_runtime() {
  local app pid file
  for app in dsgb10_rank dsfront; do
    file=rank0
    [[ "$app" != dsfront ]] || file=front
    pid=$(pgrep -u "$(id -u)" -x "$app") || abort "No active $app."
    [[ $pid =~ ^[1-9][0-9]*$ && $pid == "$(cat "${active[0]}/run/$file.pid")" &&
       $(readlink "/proc/$pid/exe") == "${active[0]}/bin/$app" ]] || abort "Unexpected $app process."
  done
  # The metrics endpoint must belong to the exact frontend identified above.
  grep -Fqxz -- "127.0.0.1:${active[1]}" "/proc/$pid/cmdline" ||
    abort "Configured loopback port does not match the running frontend."
}
verify_runtime
(cd "$old"; DRY_RUN=1 ./start-switchless.sh 9>&-) | grep -E '^  WEIGHTS += ready on all 4 ranks ' ||
  abort "Target weights or manifests are incomplete."
echo "Verified the active v1.7 runtime and the prepared v1.6 target at $old."
if [[ "$mode" != --apply ]]; then
  echo 'Check only. Pass --apply after pausing clients to switch versions.'
  exit 0
fi

verify_runtime
curl --noproxy '*' -fsS --max-time 6 "http://127.0.0.1:${active[1]}/metrics" |
  awk '/^tensorfold:requests_(running|waiting) / {
         if ($2 !~ /^0([.]0+)?$/) busy=1
         seen[$1]++
       }
       END {exit (busy || seen["tensorfold:requests_running"] != 1 || seen["tensorfold:requests_waiting"] != 1)}' ||
  abort "Service is busy or metrics are unavailable."
LOG_KEEP=1000 ./stop.sh 9>&-
cd -- "$old"
./start-switchless.sh 9>&-
curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:${backup[1]}/health" | grep -qx ok
