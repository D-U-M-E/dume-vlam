D.U.M.E. Voice V4

Use the existing perception repository, virtual environment and model files. No edits to the perception code. No duplicate camera access. The voice model is embedded in dume_voice_v4.py. The program listens to detection dictionaries. It does not run YOLO, use the images or require Nav2 or LiDAR. It never drives the chair. Keep any older autonomous command listeners disconnected while testing.

Commands

Run from this folder in Ubuntu Bash. Use one mode at a time, except monitor which can be run in another terminal.

Command

What runs

bash run_dume_v4.sh typed

Start the camera nodes and type commands. No microphone.

bash run_dume_v4.sh live

Start camera and voice nodes. Say “Hey Dummy, what do you see?”

bash run_dume_v4.sh connect-typed

Camera topics already running. Type commands here.

bash run_dume_v4.sh connect

All perception nodes already running. Listen for voice commands.

bash run_dume_v4.sh monitor

Show publisher counts, last detection counts and message ages. Voice is event-driven.

bash run_dume_v4.sh debug

Fake scene only. Type :help.

bash run_dume_v4.sh test

Offline regression suite.

The live and typed modes start the individual nodes directly, without the original start.sh or its global process cleanup. They do not automatically restart crashed nodes. Ctrl+C closes the processes started by this launcher. If the camera is already in use choose a connect mode. The launcher expects ROS 2 Lyrical, Ubuntu system Python for the listener and your friend's working perception environment at ~/dume-env. It searches ~/Coding/dume-perception and ~/dume-perception, including a dume-github subfolder. Override the paths or disable the rear camera as needed.

DUME_PERCEPTION="$HOME/path/to/folder-containing-people_node" DUME_ENV="$HOME/dume-env" DUME_BACK=0 bash run_dume_v4.sh typed

For extra detections, the detector expects extras_openvino_model/ under the folder with people_node.py. That subfolder should contain metadata.yaml, yoloe-26s-seg.xml and yoloe-26s-seg.bin. The regular detector uses its own YOLO26s weights. Keep the original repo layout. If using two computers match ROS domain, discovery settings and clocks. Frames older than 0.65 seconds or over 0.05 seconds in the future are rejected. Speech older than four seconds is ignored except stop. Wait for models to load before testing.

For Python-only usage, source /opt/ros/lyrical/setup.bash in a terminal with the perception topics already available. Use python3 dume_voice_v4.py --ros, --ros-typed or --monitor. With no arguments DEBUG=True starts simulated input and DEBUG=False listens to ROS voice and perception. SHOW_JSON=True prints full dictionaries. Optional --speak requires eSpeak. Keep the microphone away from speaker output.

Interface

Reads std_msgs/msg/String JSON on /objects, /people, /back/objects, /back/people and, in voice mode, /voice_command. The full text drives classification even if the original action is unknown. The speech node must publish the utterance. Use the wake phrase for each request. Output is JSON on /dume/intent and plain text on /dume/reply. Inspect these in another sourced terminal.

ros2 topic echo /dume/intent
ros2 topic echo /dume/reply

Try “check sensors”, “what do you see”, “who is behind me”, “find my phone”, “where is the can”, “follow person 3” using a real ID, and “tell me a joke”. A search watches incoming views for up to 45 seconds. Move the camera view manually for testing. An ID is a track, not speaker identification. Stop only cancels the local task.

Limits

Rear-camera observations have direction only. Reported object labels can appear at confidence 0.40, while target and speech checks use 0.70. Low confidence, approximate distance and null distance are not valid approach coordinates. Age is a rounded cache age. Old extras are filtered and repeated cache messages do not count as independent confirmations when the estimated observation time has not advanced enough. The upstream tracker can retain a track for about 0.8 seconds without reporting its true age, and the primary model may omit a supporting-surface fallback flag. A reported zero age or false about flag cannot prove a fresh direct depth measurement. XY is a front camera-relative estimate, not a goal pose. No hand landmarks, identity verification or calibrated base transform are inferred. Hardware safety must remain independent.