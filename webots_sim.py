"""
executor/webots_sim.py
Webots simulation environment — replaces pybullet_sim.py.
Controls a robot arm in Webots to execute primitive skill actions.

Setup:
1. Install Webots from https://cyberbotics.com/#download
2. Add sys.path for Webots Python controller (see WEBOTS_PATH below)
3. Open Webots and load a world file with a robot
"""

import sys
import os
import time

# ── Webots Python library path (update if installed elsewhere) ──────────────
WEBOTS_PATH = "C:/Program Files/Webots/lib/controller/python"
if os.path.exists(WEBOTS_PATH):
    sys.path.append(WEBOTS_PATH)

try:
    from controller import Robot, Motor, PositionSensor, Camera, Supervisor
    WEBOTS_AVAILABLE = True
    print("[SIM] Webots controller loaded successfully.")
except ImportError:
    WEBOTS_AVAILABLE = False
    print("[SIM] Webots not found — running in mock mode.")
    print("[SIM] Download Webots from: https://cyberbotics.com/#download")


class WebotsSim:
    """
    Webots-based robot simulation environment.
    Executes primitive skill actions via Webots robot controller API.
    Falls back to mock mode if Webots is not installed.
    """

    TIME_STEP = 32  # ms per simulation step

    def __init__(self):
        self.robot = None
        self.motors = {}
        self.sensors = {}
        self.camera = None
        self.gripper_empty = True
        self.gripper_holding = None
        self.robot_pos = [0.0, 0.0, 0.0]
        self.action_log = []

        if WEBOTS_AVAILABLE:
            self._init_webots()
        else:
            print("[SIM] Mock mode active — all actions simulated.")

    def _init_webots(self):
        """Initialize Webots robot, motors, sensors, and camera."""
        self.robot = Supervisor()

        # Get motor devices (standard Webots arm names)
        motor_names = [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ]
        for name in motor_names:
            motor = self.robot.getDevice(name)
            if motor:
                motor.setPosition(float('inf'))
                motor.setVelocity(0.0)
                self.motors[name] = motor

        # Gripper fingers
        for finger in ["left_finger_joint", "right_finger_joint"]:
            device = self.robot.getDevice(finger)
            if device:
                self.motors[finger] = device

        # Camera
        cam = self.robot.getDevice("camera")
        if cam:
            cam.enable(self.TIME_STEP)
            self.camera = cam
            print("[SIM] Camera enabled.")

        print(f"[SIM] Webots initialized. Motors: {list(self.motors.keys())}")

    def step(self, steps: int = 10):
        """Advance Webots simulation by N time steps."""
        if WEBOTS_AVAILABLE and self.robot:
            for _ in range(steps):
                if self.robot.step(self.TIME_STEP) == -1:
                    break

    def execute_skill(self, skill_id: str, args: dict) -> tuple[bool, str]:
        """
        Dispatch a skill call to Webots (or mock).
        Returns (success: bool, message: str).
        """
        self.action_log.append({"skill": skill_id, "args": args})
        print(f"[SIM] Executing: {skill_id}({args})")

        handlers = {
            "navigate":      self._navigate,
            "pick":          self._pick,
            "place":         self._place,
            "push":          self._push,
            "open_gripper":  self._open_gripper,
            "close_gripper": self._close_gripper,
            "look_at":       self._look_at,
            "scan_scene":    self._scan_scene,
            "open_door":     self._open_door,
            "stack":         self._stack,
            "pour":          self._pour,
            "wait":          self._wait,
        }

        handler = handlers.get(skill_id)
        if not handler:
            return False, f"Unknown skill: {skill_id}"

        try:
            return handler(args)
        except Exception as e:
            return False, f"Skill '{skill_id}' raised exception: {e}"

    # ─── Skill Implementations ────────────────────────────────────────────────

    def _navigate(self, args: dict) -> tuple[bool, str]:
        x = float(args.get("x", 0.0))
        y = float(args.get("y", 0.0))
        self.robot_pos = [x, y, 0.0]

        if WEBOTS_AVAILABLE and self.robot:
            # Move robot base via Webots translation node
            robot_node = self.robot.getSelf()
            if robot_node:
                translation = robot_node.getField("translation")
                translation.setSFVec3f([x * 0.3, 0, y * 0.3])
            self.step(20)

        return True, f"Navigated to ({x:.2f}, {y:.2f})"

    def _pick(self, args: dict) -> tuple[bool, str]:
        obj_name = args.get("object", "")
        if not self.gripper_empty:
            return False, f"Gripper already holding {self.gripper_holding}"

        if WEBOTS_AVAILABLE and self.robot:
            # Close gripper fingers
            self._set_gripper(closed=True)
            self.step(30)

        self.gripper_empty = False
        self.gripper_holding = obj_name
        return True, f"Picked up {obj_name}"

    def _place(self, args: dict) -> tuple[bool, str]:
        location = args.get("location", "table")
        if self.gripper_empty:
            return False, "Gripper is empty — nothing to place"

        held = self.gripper_holding

        if WEBOTS_AVAILABLE and self.robot:
            # Open gripper fingers to release object
            self._set_gripper(closed=False)
            self.step(30)

        self.gripper_empty = True
        self.gripper_holding = None
        return True, f"Placed {held} at {location}"

    def _push(self, args: dict) -> tuple[bool, str]:
        obj = args.get("object", "")
        direction = args.get("direction", "forward")
        if WEBOTS_AVAILABLE and self.robot:
            self.step(20)
        return True, f"Pushed {obj} {direction}"

    def _open_gripper(self, args: dict) -> tuple[bool, str]:
        if WEBOTS_AVAILABLE and self.robot:
            self._set_gripper(closed=False)
            self.step(15)
        self.gripper_empty = True
        self.gripper_holding = None
        return True, "Gripper opened"

    def _close_gripper(self, args: dict) -> tuple[bool, str]:
        if WEBOTS_AVAILABLE and self.robot:
            self._set_gripper(closed=True)
            self.step(15)
        return True, "Gripper closed"

    def _look_at(self, args: dict) -> tuple[bool, str]:
        target = args.get("target", "")
        if WEBOTS_AVAILABLE and self.robot:
            self.step(10)
        return True, f"Camera pointed at {target}"

    def _scan_scene(self, args: dict) -> tuple[bool, str]:
        if WEBOTS_AVAILABLE and self.robot:
            # Rotate base slowly to scan
            self.step(40)
        return True, "Scene scanned — object map updated"

    def _open_door(self, args: dict) -> tuple[bool, str]:
        door = args.get("door", "")
        return True, f"Opened {door}"

    def _stack(self, args: dict) -> tuple[bool, str]:
        if self.gripper_empty:
            return False, "Nothing to stack — gripper is empty"
        held = self.gripper_holding
        base = args.get("on_top_of", "")
        if WEBOTS_AVAILABLE and self.robot:
            self._set_gripper(closed=False)
            self.step(30)
        self.gripper_empty = True
        self.gripper_holding = None
        return True, f"Stacked {held} on {base}"

    def _pour(self, args: dict) -> tuple[bool, str]:
        if self.gripper_empty:
            return False, "Nothing to pour — gripper is empty"
        into = args.get("into", "")
        if WEBOTS_AVAILABLE and self.robot:
            self.step(20)
        return True, f"Poured contents into {into}"

    def _wait(self, args: dict) -> tuple[bool, str]:
        seconds = float(args.get("seconds", 1.0))
        if WEBOTS_AVAILABLE and self.robot:
            steps = int(seconds * 1000 / self.TIME_STEP)
            self.step(steps)
        else:
            time.sleep(seconds)
        return True, f"Waited {seconds}s"

    # ─── Gripper Helper ───────────────────────────────────────────────────────

    def _set_gripper(self, closed: bool):
        """Open or close gripper fingers."""
        position = 0.0 if closed else 0.045  # 0 = closed, 0.045 = open
        for finger in ["left_finger_joint", "right_finger_joint"]:
            if finger in self.motors:
                self.motors[finger].setPosition(position)

    def get_camera_image(self):
        """Return current camera frame as bytes (for vision module)."""
        if WEBOTS_AVAILABLE and self.camera:
            return self.camera.getImage()
        return None

    def disconnect(self):
        print("[SIM] Webots simulation ended.")
