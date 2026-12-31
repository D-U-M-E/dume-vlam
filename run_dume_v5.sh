#!/usr/bin/env bash
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
app="$here/dume_voice_v5.py"
mode=${1:-debug}
model=qwen3:4b-instruct-2507-q4_K_M
export OLLAMA_HOST=127.0.0.1:11434
case "$mode" in
  test|monitor) ;;
  live|typed|connect|connect-typed|debug)
    if ! ollama show "$model" >/dev/null 2>&1; then
      echo "Qwen isn't running, so only the simple phrases will work (like 'find the bottle')."
      echo "To get the rest: run ollama serve in another terminal, and bash run_dume_v5.sh setup once."
    fi
    ;;
  setup|check)
    if ! command -v ollama >/dev/null; then
      echo 'Install Ollama first using https://ollama.com/download/linux then run setup.'
      exit 1
    fi
    if ! ollama list >/dev/null 2>&1; then
      echo 'Start ollama serve in a separate terminal, then retry.'
      exit 1
    fi
    if [[ "$mode" == setup ]]; then
      ollama pull "$model"
      exec python3 "$app" check
    fi
    ollama show "$model" >/dev/null || { echo 'Run bash run_dume_v5.sh setup'; exit 1; }
    ;;
  *) echo 'Use setup, test, check, debug, live, typed, connect, connect-typed or monitor'; exit 2;;
esac
case "$mode" in
  debug|test|check) exec python3 "$app" "$mode" ;;
esac
setup="${DUME_ROS_SETUP:-/opt/ros/lyrical/setup.bash}"
if [[ -r "$setup" ]]; then source "$setup"; fi
command -v ros2 >/dev/null || { echo "Source ROS 2 Lyrical first." >&2; exit 1; }
py=/usr/bin/python3
"$py" -c 'import rclpy, std_msgs' || { echo "Missing ROS Python packages." >&2; exit 1; }
case "$mode" in
 connect) exec "$py" "$app" ros ;;
 connect-typed) exec "$py" "$app" typed ;;
 monitor) exec "$py" "$app" monitor ;;
esac
if [[ -n "${DUME_PERCEPTION:-}" ]]; then
  repo="$DUME_PERCEPTION"
else
  for base in "$here/../dume-perception" "$HOME/Coding/DUME/dume-perception" "$HOME/Coding/dume-perception" "$HOME/dume-perception" "$here" "$PWD"; do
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
arg=ros
if [[ "$mode" == typed ]]; then arg=typed; fi
"$py" "$app" "$arg"
