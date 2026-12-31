#!/usr/bin/env python3
"""Runs the real v5 node in ROS 2 against a pretend Qwen, and tries to break it.
Uses its own ROS network (domain 88, this computer only), so it can't reach the robot.
    python3 tests/live_check.py"""
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.update(ROS_DOMAIN_ID="88", ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
import rclpy  # noqa: E402
from std_msgs.msg import String  # noqa: E402

APP = Path(__file__).parent.parent / "dume_voice_v5.py"
mood = dict(wait=0.0, broken=False)


class Qwen(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        said = json.loads(body["messages"][-1]["content"])["utterance"] if body["messages"] else ""
        if said:
            time.sleep(mood["wait"])
        thing = "bottle" if "bottle" in said else "dragon"
        answer = dict(intent="approach_object", target=thing, selector="any", reply="")
        raw = json.dumps(dict(message=dict(content=json.dumps(answer)))).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw) + (99 if mood["broken"] and said else 0)))
            self.end_headers()
            self.wfile.write(raw[:20] if mood["broken"] and said else raw)
        except OSError:
            pass

    def log_message(self, *a):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), Qwen)
threading.Thread(target=server.serve_forever, daemon=True).start()
start = (f"import sys; sys.path.insert(0, {str(APP.parent)!r}); import dume_voice_v5 as v; "
         f"v.API = 'http://127.0.0.1:{server.server_port}/api/chat'; v.ros('ros')")
env = dict(os.environ, http_proxy="http://127.0.0.1:9", HTTP_PROXY="http://127.0.0.1:9")    # must be ignored
app = subprocess.Popen([sys.executable, "-c", start], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
rclpy.init()
node = rclpy.create_node("v5_check")
got, bad = [], []
node.create_subscription(String, "/dume/intent", lambda m: got.append(json.loads(m.data)), 10)
voice = node.create_publisher(String, "/voice_command", 10)
things = node.create_publisher(String, "/objects", 1)


def spin(seconds, until=lambda: False):
    end = time.time() + seconds
    while time.time() < end and not until():
        rclpy.spin_once(node, timeout_sec=0.02)


def say(text, wait=2.0, age=0.0, sure=0.9, n=1):
    got.clear()
    things.publish(String(data=json.dumps(dict(time=time.time(), objects=[
        dict(name="bottle", confidence=.9, degrees=5, meters=2.0, about=False, age=0)]))))
    spin(0.05)
    voice.publish(String(data=json.dumps(dict(time=time.time() - age, text=text, confidence=sure))))
    spin(wait, lambda: len(got) >= n)
    return [(g["intent"], g["status"]) for g in got]


def check(name, result, wanted):
    print("OK " if result == wanted else "BAD", name, result, flush=True)
    if result != wanted:
        bad.append(name)


try:
    spin(15, lambda: voice.get_subscription_count() and things.get_subscription_count()
         and node.count_publishers("/dume/intent"))
    spin(0.5)
    check("simple phrase", say("find the bottle"), [("find_object", "match")])
    check("needs Qwen", say("could you roll over to that bottle"), [("approach_object", "match")])
    check("Qwen makes something up", say("what a lovely day it is"), [("clarify", "clarify")])
    check("old order", say("find the bottle", 0.7, age=9), [])
    check("old stop still counts", say("stop", age=9), [("stop", "cancelled")])
    check("unclear stop still counts", say("forget it", sure=0.1), [("cancel", "cancelled")])
    check("very long stop still counts", say("stop " + "please " * 100), [("stop", "cancelled")])
    check("don't go", say("don't go to the bottle"), [("cancel", "negated")])
    mood["wait"] = 1.5
    say("could you roll over to that bottle", 0.3)
    check("cancel while Qwen thinks, late answer dropped", say("cancel", 3.0, n=2), [("cancel", "cancelled")])
    say("could you roll over to that bottle", 0.3)
    check("noise doesn't replace the question", say("mmm", 3.0, sure=0.1, n=2),
          [("clarify", "low_voice_confidence"), ("approach_object", "no_data")])
    mood.update(wait=0.0, broken=True)
    check("Qwen breaks halfway", say("could you roll over to that bottle"), [("unknown", "model_error")])
    mood["broken"] = False
    check("and it survives", say("could you roll over to that bottle"), [("approach_object", "match")])
    mood["wait"] = 40
    check("Qwen hangs, so it says so", say("could you roll over to that bottle", 18), [("unknown", "expired")])
    check("simple phrases still work", say("find the bottle"), [("find_object", "match")])
    names = {t for t, _ in node.get_topic_names_and_types()}
    check("it has no way to drive", sorted(n for n in names if "vel" in n or "goal" in n), [])
finally:
    app.terminate()
    out = app.communicate(timeout=10)[0]
    server.shutdown()
check("speech isn't printed", [x for x in ("roll over", "lovely") if x in out], [])
sys.exit(f"{len(bad)} failed: {bad}\n{out}" if bad else 0)
