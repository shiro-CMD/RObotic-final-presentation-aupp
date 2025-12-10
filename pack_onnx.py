#!/usr/bin/env python3
"""
Symbol-Controlled Robot (ONNX)
Uses your arrow_cnn.onnx to drive the AUPPBot.
Classes: DOWN, LEFT, RIGHT, UP (from arrow_cnn.labels.json)
"""

import os
import time
from threading import Thread, Lock
from typing import Tuple, Optional

import cv2
import numpy as np
import onnxruntime as ort

# Flask is optional; if missing, we run in headless (no web UI) mode.
try:
    from flask import Flask, Response, jsonify, make_response  # type: ignore[import-not-found]
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    print("[WARN] Flask not installed; web UI disabled. Install with `pip install flask` to enable the dashboard.")

# --- Config ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "arrow_cnn.onnx")
LABELS_PATH = os.path.join(SCRIPT_DIR, "arrow_cnn.labels.json")   # produced at export
IMG_SIZE = 96                           # use 224 if you exported EfficientNet_B0
USE_IMAGENET_NORM = False               # True if model is EfficientNet_B0, else False
CONF_THRESH = 0.65
MIN_CONF_DIFF = 0.08
CAM_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
SKIP_FRAMES = 2
FLIP_CAMERA = False
JPEG_QUALITY = 80

# Robot port/speeds
ROBOT_PORT = "/dev/ttyUSB0"
DRIVE_SPEED = 30  # Increased from 15 - motors may need higher speed to move
TURN_SPEED = 35    # Increased from 23
MOVE_TIME = 2.0
TURN_TIME_90 = 1.0

# Motor layout for 4-wheel robot:
# motor1 = Front Left wheel
# motor2 = Front Right wheel  
# motor3 = Rear Left wheel
# motor4 = Rear Right wheel
# OR (depending on your robot's configuration):
# motor1 = Left side (front)
# motor2 = Left side (rear)
# motor3 = Right side (front)
# motor4 = Right side (rear)

# Symbol → action mapping
ACTION_MAP = {
    "UP": "forward",
    "DOWN": "backward",
    "LEFT": "left_then_forward",
    "RIGHT": "right_then_forward",
}

# --- Robot module - import from local auppbot.py file ---
import sys
# Add current directory to path to ensure we can import auppbot.py
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    # Try importing from local auppbot.py file
    from auppbot import AUPPBot
    AUPPBOT_AVAILABLE = True
    print(f"✓ Successfully imported AUPPBot from auppbot.py")
except ImportError as e:
    try:
        # Fallback to autobot if auppbot not found
        from autobot import AUPPBot
        AUPPBOT_AVAILABLE = True
        print(f"✓ Successfully imported AUPPBot from autobot")
    except ImportError:
        AUPPBOT_AVAILABLE = False
        print(f"⚠ auppbot/autobot module not found - simulation mode only")
        print(f"  Import error: {e}")
        print(f"  Make sure auppbot.py is in the same directory as pack_onnx.py")

# --- Helpers ---
def load_labels(path: str):
    import json
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["classes"]

def preprocess(frame: np.ndarray) -> np.ndarray:
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    if USE_IMAGENET_NORM:
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    else:
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1)).astype(np.float32)
    return np.expand_dims(img, 0)

class ONNXClassifier:
    def __init__(self, model_path: str, class_names: list[str]):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        self.class_names = class_names
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        print(f"✓ Model loaded: {model_path}")
        print(f"✓ Classes: {self.class_names}")

    def predict(self, frame: np.ndarray):
        x = preprocess(frame)
        logits = self.session.run([self.output_name], {self.input_name: x})[0][0]
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        idx = int(np.argmax(probs))
        pred = self.class_names[idx] if idx < len(self.class_names) else f"class_{idx}"
        conf = float(probs[idx])
        sorted_probs = np.sort(probs)[::-1]
        diff = sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0)
        return pred, idx, conf, probs, diff

class RobotController:
    def __init__(self, robot: Optional["AUPPBot"]):
        self.robot = robot
        self.enabled = robot is not None
        self.lock = Lock()
        self.is_acting = False
        self.last_action_time = 0  # 0 means no previous action, so first action will always pass cooldown check
        self.cooldown = 0.5  # Reduced cooldown to 0.5s after action completes (was 2.0s)
    
    def test_motors(self):
        """Manual test function to verify motors work"""
        if not self.enabled or self.robot is None:
            print("[SIM] Cannot test motors - robot not enabled")
            return
        print("\n🧪 MANUAL MOTOR TEST")
        print("=" * 50)
        try:
            print("Testing FORWARD for 1 second...")
            self.robot.motor1.forward(30)
            self.robot.motor2.forward(30)
            self.robot.motor3.forward(30)
            self.robot.motor4.forward(30)
            time.sleep(1.0)
            self.robot.stop_all()
            print("✓ Forward test complete")
            time.sleep(0.5)
            
            print("Testing BACKWARD for 1 second...")
            self.robot.motor1.backward(30)
            self.robot.motor2.backward(30)
            self.robot.motor3.backward(30)
            self.robot.motor4.backward(30)
            time.sleep(1.0)
            self.robot.stop_all()
            print("✓ Backward test complete")
            print("=" * 50)
            print("If motors didn't move, check:")
            print("  1. Serial connection to robot")
            print("  2. Motor power supply")
            print("  3. Motor wiring")
        except Exception as e:
            print(f"✗ Motor test failed: {e}")
            import traceback
            traceback.print_exc()

    def stop(self):
        with self.lock:
            if self.enabled:
                try: self.robot.stop_all()
                except Exception as e: print(f"⚠ stop error: {e}")
            else:
                print("[SIM] STOP")

    def apply(self, symbol: str):
        action = ACTION_MAP.get(symbol, "stop")
        print(f"🤖 RobotController.apply() called: symbol='{symbol}' -> action='{action}'")
        if action == "stop":
            self.stop()
            return
        now = time.time()
        with self.lock:
            if self.is_acting:
                print(f"  ⏸ Skipping - action already in progress")
                return
            # If last_action_time is 0, it means no previous action, so allow it
            if self.last_action_time > 0:
                time_since_last = now - self.last_action_time
                if time_since_last < self.cooldown:
                    print(f"  ⏸ Skipping - cooldown active ({time_since_last:.2f}s < {self.cooldown}s)")
                    return
            self.is_acting = True
        print(f"  ✅ Starting action thread for '{action}'")
        Thread(target=self._exec, args=(action,), daemon=True).start()

    def _exec(self, action: str):
        try:
            print(f"🚀 _exec() started: action='{action}', enabled={self.enabled}, robot={self.robot is not None}")
            if not self.enabled or self.robot is None:
                print(f"[SIM] {action}")
                time.sleep(MOVE_TIME)
                return

            print(f"  → Executing '{action}' on robot using auppbot.py...")
            if action == "forward":
                print(f"    Setting all 4 motors forward at speed {DRIVE_SPEED} (via auppbot.py)")
                try:
                    print(f"      → motor1.forward({DRIVE_SPEED}) [auppbot]")
                    self.robot.motor1.forward(DRIVE_SPEED)
                    print(f"      → motor2.forward({DRIVE_SPEED}) [auppbot]")
                    self.robot.motor2.forward(DRIVE_SPEED)
                    print(f"      → motor3.forward({DRIVE_SPEED}) [auppbot]")
                    self.robot.motor3.forward(DRIVE_SPEED)
                    print(f"      → motor4.forward({DRIVE_SPEED}) [auppbot]")
                    self.robot.motor4.forward(DRIVE_SPEED)
                    time.sleep(0.1)  # Increased delay to ensure commands are sent
                    print(f"    ✓ All 4 motors set to forward, moving for {MOVE_TIME}s...")
                    print(f"    [MOTORS SHOULD BE MOVING NOW - CHECK PHYSICALLY]")
                    time.sleep(MOVE_TIME)
                    print(f"    [MOVE TIME COMPLETE]")
                except Exception as motor_err:
                    print(f"    ✗ Motor error: {motor_err}")
                    import traceback
                    traceback.print_exc()
                    raise
            elif action == "backward":
                print(f"    Setting all 4 motors backward at speed {DRIVE_SPEED} (via auppbot.py)")
                try:
                    print(f"      → motor1.backward({DRIVE_SPEED}) [auppbot]")
                    self.robot.motor1.backward(DRIVE_SPEED)
                    print(f"      → motor2.backward({DRIVE_SPEED}) [auppbot]")
                    self.robot.motor2.backward(DRIVE_SPEED)
                    print(f"      → motor3.backward({DRIVE_SPEED}) [auppbot]")
                    self.robot.motor3.backward(DRIVE_SPEED)
                    print(f"      → motor4.backward({DRIVE_SPEED}) [auppbot]")
                    self.robot.motor4.backward(DRIVE_SPEED)
                    time.sleep(0.1)  # Increased delay to ensure commands are sent
                    print(f"    ✓ All 4 motors set to backward, moving for {MOVE_TIME}s...")
                    print(f"    [MOTORS SHOULD BE MOVING NOW - CHECK PHYSICALLY]")
                    time.sleep(MOVE_TIME)
                    print(f"    [MOVE TIME COMPLETE]")
                except Exception as motor_err:
                    print(f"    ✗ Motor error: {motor_err}")
                    import traceback
                    traceback.print_exc()
                    raise
            elif action == "right_then_forward":
                print(f"    Step 1: Turning RIGHT at speed {TURN_SPEED}")
                try:
                    self.robot.motor1.forward(TURN_SPEED)
                    self.robot.motor2.forward(TURN_SPEED)
                    self.robot.motor3.backward(TURN_SPEED)
                    self.robot.motor4.backward(TURN_SPEED)
                    time.sleep(0.05)
                    time.sleep(TURN_TIME_90)
                    print(f"    Step 2: Stopping, then moving FORWARD")
                    self.robot.stop_all(); time.sleep(0.1)
                    self.robot.motor1.forward(DRIVE_SPEED)
                    self.robot.motor2.forward(DRIVE_SPEED)
                    self.robot.motor3.forward(DRIVE_SPEED)
                    self.robot.motor4.forward(DRIVE_SPEED)
                    time.sleep(0.05)
                    time.sleep(MOVE_TIME)
                except Exception as motor_err:
                    print(f"    ✗ Motor error: {motor_err}")
                    raise
            elif action == "left_then_forward":
                print(f"    Step 1: Turning LEFT at speed {TURN_SPEED}")
                try:
                    self.robot.motor1.backward(TURN_SPEED)
                    self.robot.motor2.backward(TURN_SPEED)
                    self.robot.motor3.forward(TURN_SPEED)
                    self.robot.motor4.forward(TURN_SPEED)
                    time.sleep(0.05)
                    time.sleep(TURN_TIME_90)
                    print(f"    Step 2: Stopping, then moving FORWARD")
                    self.robot.stop_all(); time.sleep(0.1)
                    self.robot.motor1.forward(DRIVE_SPEED)
                    self.robot.motor2.forward(DRIVE_SPEED)
                    self.robot.motor3.forward(DRIVE_SPEED)
                    self.robot.motor4.forward(DRIVE_SPEED)
                    time.sleep(0.05)
                    time.sleep(MOVE_TIME)
                except Exception as motor_err:
                    print(f"    ✗ Motor error: {motor_err}")
                    raise
            print(f"  → Stopping all motors (via auppbot.py stop_all())")
            self.robot.stop_all()
            print(f"  ✓ Action '{action}' completed successfully")
        except Exception as e:
            print(f"  ✗ ERROR in _exec('{action}'): {e}")
            import traceback
            traceback.print_exc()
            if self.enabled and self.robot:
                try:
                    print(f"  Attempting emergency stop...")
                    self.robot.stop_all()
                except Exception as stop_err:
                    print(f"  ✗ Emergency stop failed: {stop_err}")
        finally:
            with self.lock:
                self.is_acting = False
                self.last_action_time = time.time()

class Camera:
    def __init__(self, index=0, width=640, height=480):
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera {index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap = cap
        self.ok, self.frame = cap.read()
        self.lock = Lock()
        self.running = True
        Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.ok, self.frame = ok, frame
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ok, None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()

# --- Init ---
print("\n=== Symbol Control Robot (ONNX) ===")
print(f"Model path : {MODEL_PATH}")
print(f"Labels path: {LABELS_PATH}")
_robot = None
ROBOT_ENABLED = False
if AUPPBOT_AVAILABLE and os.path.exists(ROBOT_PORT):
    try:
        _robot = AUPPBot(port=ROBOT_PORT, baud=115200, auto_safe=True)
        ROBOT_ENABLED = True
        print(f"✓ Robot connected on {ROBOT_PORT} using auppbot.py")
        print(f"  Robot class: {type(_robot).__name__} from {type(_robot).__module__}")
        print(f"  Testing motor connection...")
        try:
            # More thorough test - test each motor individually
            print(f"    Testing motor1 forward at speed 20...")
            _robot.motor1.forward(20)
            time.sleep(0.3)
            _robot.motor1.stop()
            print(f"    ✓ Motor1 test passed")
            
            print(f"    Testing motor2 forward at speed 20...")
            _robot.motor2.forward(20)
            time.sleep(0.3)
            _robot.motor2.stop()
            print(f"    ✓ Motor2 test passed")
            
            print(f"    Testing motor3 forward at speed 20...")
            _robot.motor3.forward(20)
            time.sleep(0.3)
            _robot.motor3.stop()
            print(f"    ✓ Motor3 test passed")
            
            print(f"    Testing motor4 forward at speed 20...")
            _robot.motor4.forward(20)
            time.sleep(0.3)
            _robot.motor4.stop()
            print(f"    ✓ Motor4 test passed")
            
            _robot.stop_all()
            print(f"  ✓ All motor tests successful")
        except Exception as test_e:
            print(f"  ⚠ Motor test failed: {test_e}")
            import traceback
            traceback.print_exc()
            print(f"  Continuing anyway...")
    except Exception as e:
        print(f"⚠ Robot connection failed: {e}")
else:
    print("⚠ Robot not available - simulation mode")

class_names = load_labels(LABELS_PATH) if os.path.exists(LABELS_PATH) else ["DOWN","LEFT","RIGHT","UP"]
if not os.path.exists(LABELS_PATH):
    print(f"⚠ Labels file not found, using default classes: {class_names}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Please place arrow_cnn.onnx next to pack_onnx.py.")
classifier = ONNXClassifier(MODEL_PATH, class_names)
controller = RobotController(_robot)

# Optional: Uncomment the line below to run a manual motor test on startup
# This will test motors immediately after connection - useful for debugging
# controller.test_motors()
print(f"\n📋 Configuration:")
print(f"  Class names: {class_names}")
print(f"  Action map: {ACTION_MAP}")
print(f"  Robot enabled: {ROBOT_ENABLED}")
print(f"  Confidence threshold: {CONF_THRESH:.0%}")
print(f"  Min confidence diff: {MIN_CONF_DIFF}")
print(f"  Drive speed: {DRIVE_SPEED}, Turn speed: {TURN_SPEED}")
print(f"  Move time: {MOVE_TIME}s, Turn time: {TURN_TIME_90}s")
print(f"  Action cooldown: {controller.cooldown}s\n")

print("Initializing camera...")
cam = Camera(CAM_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT)
print("✓ Camera ready")

state = {"last_class": None, "last_conf": 0.0, "last_probs": None, "count": 0}

# --- Web UI (optional) ---
if FLASK_AVAILABLE:
    app = Flask(__name__)

    def generate_stream():
        frame_count = 0
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                time.sleep(0.02); continue
            if FLIP_CAMERA:
                frame = cv2.flip(frame, 1)
            annotated = frame.copy()
            frame_count += 1

            if frame_count % SKIP_FRAMES == 0:
                try:
                    pred, idx, conf, probs, diff = classifier.predict(frame)
                    state.update({"last_class": pred, "last_conf": conf, "last_probs": probs, "count": state["count"] + 1})
                    confident = conf >= CONF_THRESH and diff >= MIN_CONF_DIFF
                    print(f"[{state['count']:05d}] Detected: '{pred}' | Conf: {conf:.1%} | Diff: {diff:.3f} | Confident: {confident}")
                    print(f"    Threshold check: conf >= {CONF_THRESH:.1%}? {conf >= CONF_THRESH} | diff >= {MIN_CONF_DIFF:.3f}? {diff >= MIN_CONF_DIFF}")
                    if confident:
                        print(f"  ✅ CONFIDENT DETECTION - Applying action for '{pred}'")
                        print(f"  → Calling controller.apply('{pred}')")
                        controller.apply(pred)
                        action = ACTION_MAP.get(pred, "stop").upper()
                        color = (0, 255, 0)
                        label = f"{pred} | {conf:.0%} | {action}"
                    else:
                        print(f"  ⚠ NOT CONFIDENT - Not applying action (conf: {conf:.1%}, need: {CONF_THRESH:.1%})")
                        controller.stop()
                        color = (128, 128, 128)
                        label = f"{pred} | {conf:.0%} (need {CONF_THRESH:.0%})"
                    cv2.putText(annotated, label, (15, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2, cv2.LINE_AA)
                except Exception as e:
                    print(f"⚠ Inference error: {e}")
                    controller.stop()

            status = "ROBOT: " + ("ACTIVE" if ROBOT_ENABLED else "SIM")
            cv2.putText(annotated, status, (15, annotated.shape[0]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if ROBOT_ENABLED else (128, 128, 128), 2)

            ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                continue
            jb = jpeg.tobytes()
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n"
                   b"Content-Length: " + str(len(jb)).encode() + b"\r\n"
                   b"\r\n" + jb + b"\r\n")

    @app.route("/")
    def index():
        return make_response("<h3>Symbol Control Robot</h3><img src='/stream'>", 200)

    @app.route("/stream")
    def stream():
        return Response(generate_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/health")
    def health():
        ok, _ = cam.read()
        return jsonify({
            "camera_ok": bool(ok),
            "robot_enabled": ROBOT_ENABLED,
            "detected_class": state["last_class"],
            "confidence": state["last_conf"],
            "inference_count": state["count"],
        })
else:
    app = None

def main():
    if FLASK_AVAILABLE and app is not None:
        import socket
        def local_ip():
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("8.8.8.8", 80))
                ip = s.getsockname()[0]; s.close(); return ip
            except: return "localhost"
        ip = local_ip()
        print(f"Web UI: http://localhost:5000  (or http://{ip}:5000)")
        try:
            app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
        finally:
            controller.stop()
            cam.release()
            if ROBOT_ENABLED and _robot:
                _robot.close()
    else:
        print("[WARN] Flask not available; running headless. Install with `pip install flask` for web UI.")
        frame_count = 0
        try:
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue
                frame_count += 1
                if frame_count % SKIP_FRAMES != 0:
                    continue
                try:
                    pred, idx, conf, probs, diff = classifier.predict(frame)
                    state.update({"last_class": pred, "last_conf": conf, "last_probs": probs, "count": state["count"] + 1})
                    confident = conf >= CONF_THRESH and diff >= MIN_CONF_DIFF
                    print(f"[{state['count']:05d}] Detected: '{pred}' | Conf: {conf:.1%} | Diff: {diff:.3f} | Confident: {confident}")
                    print(f"    Threshold check: conf >= {CONF_THRESH:.1%}? {conf >= CONF_THRESH} | diff >= {MIN_CONF_DIFF:.3f}? {diff >= MIN_CONF_DIFF}")
                    if confident:
                        print(f"  ✅ CONFIDENT DETECTION - Applying action for '{pred}'")
                        print(f"  → Calling controller.apply('{pred}')")
                        controller.apply(pred)
                        action = ACTION_MAP.get(pred, "stop").upper()
                        print(f"[{state['count']:05d}] {pred} | {conf:.0%} | {action}")
                    else:
                        print(f"  ⚠ NOT CONFIDENT - Not applying action (conf: {conf:.1%}, need: {CONF_THRESH:.1%})")
                        controller.stop()
                        print(f"[{state['count']:05d}] {pred} | {conf:.0%} (need {CONF_THRESH:.0%})")
                except Exception as e:
                    print(f"⚠ Inference error: {e}")
                    controller.stop()
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            controller.stop()
            cam.release()
            if ROBOT_ENABLED and _robot:
                _robot.close()

if __name__ == "__main__":
    main()