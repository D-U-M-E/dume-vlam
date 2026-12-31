# D.U.M.E. voice v5

D.U.M.E. listens to a transcript, interprets the request and checks the latest camera detections. It prints and publishes previews. It has no Nav2 client, motor output, emergency call or hardware stop function. Keep preview topics disconnected from actuators. Stop v4 before running v5.

## First run on Ubuntu

Keep `run_dume_v5.sh` and `dume_voice_v5.py` together. Python 3.10+ and Bash are enough for the offline tests. No Python packages or model files belong in Git. For language inference, install [Ollama for Linux](https://ollama.com/download/linux) on the computer running v5. If already installed, skip the first three lines.

```bash
sudo apt update && sudo apt install -y curl zstd
curl -fsSL https://ollama.com/install.sh -o "$HOME/dume-ollama-install.sh"
sh "$HOME/dume-ollama-install.sh"
bash run_dume_v5.sh test
bash run_dume_v5.sh setup
bash run_dume_v5.sh debug
```

Review the installer before running it. It may ask for sudo. If the daemon is unavailable, run `ollama serve` in another terminal and leave it open. Setup pulls [Qwen3 4B Instruct 2507 Q4_K_M](https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M) (about 2.5 GB plus the runtime) and runs four real model checks. First load can be slow. The model stays in Ollama's store. After setup, local inference uses 127.0.0.1:11434. There is no API key, separate training step, PyTorch install or manual Hugging Face download.

## Try it

Debug starts with no detections. Type one line at a time.

```text
find my phone
/demo
please go to the water bottle
what am I holding
follow me
could you stick with me for a while
tell me a joke
/clear
/quit
```

Only /demo creates simulated data. It supplies a person, chair, phone and bottle. It never runs in ROS modes. The source field distinguishes exact phrases from Qwen. Simple controls like cancel bypass both. Use `bash run_dume_v5.sh check` to time Qwen directly even for common phrases. These examples test plumbing, not general accuracy.

## ROS 2 Lyrical

Use your friend's working Kinect, YOLO and Whisper installation. Keep their model files and Python dependencies there. A typical layout is as follows.

```text
~/Coding/DUME/dume-vlam/dume_voice_v5.py
~/Coding/DUME/dume-vlam/run_dume_v5.sh
~/Coding/DUME/dume-perception/people_node.py
~/Coding/DUME/dume-perception/voice_node.py
~/Coding/DUME/dume-perception/back_node.py   (optional)
~/dume-env/bin/activate
```

The launcher also checks ~/dume-perception, ~/Coding/dume-perception and the dume-github subfolder. To override discovery, set DUME_PERCEPTION to the exact directory with people_node.py and DUME_ENV to the perception virtual environment. The listener uses /usr/bin/python3 with ROS sourced. Set DUME_BACK=0 to skip the rear camera.

| bash run_dume_v5.sh mode | What starts |
|---|---|
| live | Perception, voice and v5 |
| typed | Cameras and v5 with keyboard input |
| connect | Only v5, listening to existing perception and voice nodes |
| connect-typed | Only v5, using existing cameras and keyboard input |
| monitor | Print fresh detections and incoming voice without running Qwen |
| debug | Keyboard, no ROS |
| test | Offline logic checks, no ROS or Qwen |
| check | Qwen checks and timing, no ROS |

Choose live if perception is closed. Choose connect if it is running. Do not start two camera owners. Say “Hey Dummy, find my phone.” If the transcript is wrong, check the microphone and Whisper first. The provided voice node prefers a C270 microphone. Replies are text only. Press Ctrl+C to stop the launcher. Connect leaves independently launched processes alone.

On separate machines, run perception on the camera machine and connect on the v5 machine. ROS discovery must work across the network with matching ROS_DOMAIN_ID and synchronized clocks. In a second terminal, run these checks individually.

```bash
source /opt/ros/lyrical/setup.bash
ros2 topic list
ros2 topic echo /voice_command --once
ros2 topic echo /objects --once
ros2 topic echo /dume/intent
```

## Message contract

All topics below use std_msgs/msg/String. Inputs contain JSON. Voice uses text, time in ROS seconds, and confidence. The original action and place are optional hints ignored by v5. Objects use time and an objects list of name, confidence, degrees, meters and optional age and about. People use time, count and equal-length ids, confidence, degrees and meters arrays. Topics are /voice_command, /objects, /people, /back/objects and /back/people. No raw images are opened by v5.

The /dume/intent JSON includes preview_only=true, intent, status and reply. Scene results also include target, selector, matches and fresh_topics. /dume/reply is plain text. Positive angles are left. Never treat a missing distance as zero or a clear path.

- Exact phrases and conservative cancellation checks run locally. Other text goes to Qwen as an utterance with up to 20 seconds of previous intent context. Qwen never provides coordinates. Python selects current observations after parsing. No persistent object map.
- Live mode keeps camera callbacks responsive during inference. The newest accepted request supersedes older results. An already running model call may continue in the background. Voice older than 5 seconds is rejected. Live results older than 15 seconds expire. Test latency with check. Slow machines can still use exact phrases.
- Minimum confidence is 0.60 for voice and 0.50 for detections. Detection age limit is 0.8 seconds including reported extra age. The upstream tracker can retain objects while reporting age zero. Fresh messages do not guarantee the object is still present.
- Find checks the current view once. Follow reports a candidate ID, never speaker identity. Approximate or rear range is discarded. Holding estimates nearby candidates within 0.65 m in the horizontal plane. It cannot verify a grasp. Multiple matches can require clarification.
- Room, docking, help, turning and other requests are labels only. The model can misunderstand speech and invent conversational details. No safety decision should depend on it. Use an independent physical emergency stop.

## What changed on the fixes branch

- Stop, cancel, "forget it", "wait" and "don't go" always count, even when they're old, unclear or long.
- What Qwen answers has to match what was said. An object nobody mentioned, or an order with an "if" in it, becomes a question back.
- It works without Ollama for the simple phrases, and says so. If Qwen hangs, it tells you after 15 seconds.
- What people say isn't printed. `DUME_SHOW_SPEECH=1` turns that on.
- Going to something needs a sighting newer than 0.8 s. Finding it allows 3 s.
- One dead camera is reported as "I can't tell", not as "it isn't there".

Tests: `python3 -m pytest -q tests` needs nothing. `python3 tests/live_check.py` needs ROS, and uses its own private ROS network.
