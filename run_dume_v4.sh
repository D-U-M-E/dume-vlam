#!/usr/bin/env bash
# Keep this next to dume_voice_v4.py. No edits to dume-perception.
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
app="$here/dume_voice_v4.py"
[[ -r "$app" ]] || { echo "Place dume_voice_v4.py next to this launcher." >&2; exit 1; }
mode=${1:-live}
if (( $# )); then shift; fi
case "$mode" in
  debug|test) exec python3 "$app" "--$mode" "$@" ;;
  live|typed|connect|connect-typed|monitor) ;;
  *) echo "Modes: live, typed, connect, connect-typed, monitor, debug, test"; exit 2 ;;
esac
setup="${DUME_ROS_SETUP:-/opt/ros/lyrical/setup.bash}"
if [[ -r "$setup" ]]; then source "$setup"; fi
command -v ros2 >/dev/null || { echo "Source ROS 2 Lyrical first." >&2; exit 1; }
py=/usr/bin/python3
"$py" -c 'import rclpy, std_msgs' || { echo "Missing ROS Python packages." >&2; exit 1; }
case "$mode" in
 connect) exec "$py" "$app" --ros "$@" ;;
 connect-typed) exec "$py" "$app" --ros-typed "$@" ;;
 monitor) exec "$py" "$app" --monitor ;;
esac
if [[ -n "${DUME_PERCEPTION:-}" ]]; then
  repo="$DUME_PERCEPTION"
else
  for base in "$HOME/Coding/dume-perception" "$HOME/dume-perception" "$here" "$PWD"; do
    for dir in "$base" "$base/dume-github"; do
      if [[ -f "$dir/people_node.py" ]]; then repo="$dir"; break 2; fi
    done
  done
fi
[[ -n "${repo:-}" ]] && [[ -f "$repo/people_node.py" ]] || {
  echo 'Set DUME_PERCEPTION to the folder containing people_node.py.' >&2; exit 1; }
venv="${DUME_ENV:-$HOME/dume-env}"
[[ -r "$venv/bin/activate" ]] || { echo "Missing perception environment at $venv. Install your friend's dependencies first." >&2; exit 1; }
cd "$repo"
nodes=(people_node.py)
if [[ -f back_node.py && "${DUME_BACK:-1}" == 1 ]]; then nodes+=(back_node.py); fi
if [[ "$mode" == live ]]; then
  [[ -f voice_node.py ]] || { echo "Missing voice_node.py. Use typed mode."; exit 1; }
  nodes+=(voice_node.py)
fi
[[ -f extras_openvino_model/metadata.yaml ]] || echo "No extras_openvino_model folder here. Extended labels may be unavailable."
for node in "${nodes[@]}"; do
  if pgrep -u "$UID" -f "(^|/| )python[.0-9]* .*${node//./\\.}([[:space:]]|$)" >/dev/null; then
    echo "Detected an existing $node. Use connect or connect-typed to avoid duplicate camera access." >&2
    exit 1
  fi
done
children=()
cleanup() {
  trap - EXIT
  trap '' INT TERM HUP
  local pid
  for pid in "${children[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  for pid in "${children[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
echo "Launching from $PWD. Give the models time to load. Ctrl+C to finish."
for node in "${nodes[@]}"; do
  (source "$venv/bin/activate"; exec setsid python "$node") &
  children+=("$!")
done
arg=--ros
if [[ "$mode" == typed ]]; then arg=--ros-typed; fi
"$py" "$app" "$arg" "$@"