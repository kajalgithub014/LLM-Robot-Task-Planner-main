"""
executor/pybullet_sim.py
PyBullet simulation environment.
Loads a tabletop scene with a robot arm and executes primitive skill actions.
"""

import time
import math
import numpy as np

try:
    import pybullet as p
    import pybullet_data
    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False
    print("[SIM] PyBullet not installed — running in mock mode.")


class PyBulletSim:
    """
    Tabletop manipulation environment.
    - Robot: simple kinematic arm (or Kuka IIWA if available)
    - Objects: cups, blocks, bin placed on a table
    - Actions: navigate, pick, place, push, scan_scene, etc.
    """

    def __init__(self, gui: bool = True):
        self.gui = gui
        self.robot_id = None
        self.object_registry = {}   # {body_id: name}
        self.gripper_empty = True
        self.gripper_holding = None
        self._held_body_id = None
        self.robot_pos = [0.0, 0.0, 0.0]
        self.action_log = []

        if PYBULLET_AVAILABLE:
            self._init_pybullet()

    def _init_pybullet(self):
        mode = p.GUI if self.gui else p.DIRECT
        self.physics_client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setRealTimeSimulation(0)

        # Load plane and table
        p.loadURDF("plane.urdf")
        self.table_id = p.loadURDF(
            "table/table.urdf",
            basePosition=[0.5, 0.0, 0.0],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            globalScaling=0.5
        )

        # Load Kuka arm as robot
        self.robot_id = p.loadURDF(
            "kuka_iiwa/model.urdf",
            basePosition=[-0.1, 0.0, 0.63],
            useFixedBase=True
        )
        self.num_joints = p.getNumJoints(self.robot_id)

        # Load objects
        self._load_objects()
        print("[SIM] PyBullet simulation initialized.")

    def _load_objects(self):
        """Load tabletop objects: red cup, blue block, bin."""
        # Red cup
        cup_id = p.loadURDF(
            "cylinder.urdf",
            basePosition=[0.30, 0.50, 0.70],
            globalScaling=0.05
        ) if p.isConnected() else None

        # Blue block (use cube URDF)
        block_id = p.loadURDF(
            "cube_small.urdf",
            basePosition=[0.55, 0.40, 0.68]
        ) if p.isConnected() else None

        # Bin (tray)
        bin_id = p.loadURDF(
            "tray/traybox.urdf",
            basePosition=[0.80, 0.20, 0.63],
            globalScaling=0.4
        ) if p.isConnected() else None

        if cup_id is not None:
            self.object_registry[cup_id] = "red_cup"
            p.changeVisualShape(cup_id, -1, rgbaColor=[1, 0.1, 0.1, 1])
        if block_id is not None:
            self.object_registry[block_id] = "blue_block"
            p.changeVisualShape(block_id, -1, rgbaColor=[0.1, 0.3, 1, 1])
        if bin_id is not None:
            self.object_registry[bin_id] = "bin"

    def step_sim(self, steps: int = 60):
        """Advance simulation by N steps."""
        if PYBULLET_AVAILABLE and p.isConnected():
            for _ in range(steps):
                p.stepSimulation()
                if self.gui:
                    time.sleep(1.0 / 240.0)

    # ─── Skill Executors ──────────────────────────────────────────────────────

    def execute_skill(self, skill_id: str, args: dict) -> tuple[bool, str]:
        """
        Dispatch a skill call. Returns (success, message).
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

    def _navigate(self, args: dict) -> tuple[bool, str]:
        x = args.get("x", 0.0)
        y = args.get("y", 0.0)
        self.robot_pos = [x, y, 0.0]
        if PYBULLET_AVAILABLE and p.isConnected():
            p.resetBasePositionAndOrientation(
                self.robot_id, [-0.1 + x * 0.1, y * 0.1, 0.63],
                p.getQuaternionFromEuler([0, 0, 0])
            )
            self.step_sim(30)
        return True, f"Navigated to ({x:.2f}, {y:.2f})"

    def _pick(self, args: dict) -> tuple[bool, str]:
        obj_name = args.get("object", "")
        if not self.gripper_empty:
            return False, f"Gripper already holding {self.gripper_holding}"

        # Find body id
        body_id = next((bid for bid, name in self.object_registry.items() if name == obj_name), None)
        if body_id is None:
            return False, f"Object '{obj_name}' not found in scene"

        self.gripper_empty = False
        self.gripper_holding = obj_name
        self._held_body_id = body_id

        if PYBULLET_AVAILABLE and p.isConnected():
            # Move object to gripper (kinematic pick)
            pos, _ = p.getBasePositionAndOrientation(self.robot_id)
            p.resetBasePositionAndOrientation(
                body_id, [pos[0], pos[1], pos[2] + 0.15],
                p.getQuaternionFromEuler([0, 0, 0])
            )
            self.step_sim(30)

        return True, f"Picked up {obj_name}"

    def _place(self, args: dict) -> tuple[bool, str]:
        location = args.get("location", "table")
        if self.gripper_empty:
            return False, "Gripper is empty — nothing to place"

        held = self.gripper_holding
        body_id = self._held_body_id

        if PYBULLET_AVAILABLE and p.isConnected() and body_id is not None:
            target_bid = next((bid for bid, n in self.object_registry.items() if n == location), None)
            if target_bid:
                tpos, _ = p.getBasePositionAndOrientation(target_bid)
                drop_pos = [tpos[0], tpos[1], tpos[2] + 0.1]
            else:
                drop_pos = [self.robot_pos[0], self.robot_pos[1], 0.68]
            p.resetBasePositionAndOrientation(body_id, drop_pos, p.getQuaternionFromEuler([0, 0, 0]))
            self.step_sim(60)

        self.gripper_empty = True
        self.gripper_holding = None
        self._held_body_id = None
        return True, f"Placed {held} at {location}"

    def _push(self, args: dict) -> tuple[bool, str]:
        return True, f"Pushed {args.get('object')} {args.get('direction')}"

    def _open_gripper(self, args: dict) -> tuple[bool, str]:
        self.gripper_empty = True
        self.gripper_holding = None
        return True, "Gripper opened"

    def _close_gripper(self, args: dict) -> tuple[bool, str]:
        return True, "Gripper closed"

    def _look_at(self, args: dict) -> tuple[bool, str]:
        return True, f"Camera pointed at {args.get('target')}"

    def _scan_scene(self, args: dict) -> tuple[bool, str]:
        self.step_sim(30)
        return True, "Scene scanned — object map updated"

    def _open_door(self, args: dict) -> tuple[bool, str]:
        return True, f"Opened {args.get('door')}"

    def _stack(self, args: dict) -> tuple[bool, str]:
        if self.gripper_empty:
            return False, "Nothing to stack — gripper is empty"
        held = self.gripper_holding
        base = args.get("on_top_of", "")
        self.gripper_empty = True
        self.gripper_holding = None
        return True, f"Stacked {held} on {base}"

    def _pour(self, args: dict) -> tuple[bool, str]:
        if self.gripper_empty:
            return False, "Nothing to pour — gripper is empty"
        return True, f"Poured contents into {args.get('into')}"

    def _wait(self, args: dict) -> tuple[bool, str]:
        seconds = args.get("seconds", 1.0)
        if self.gui:
            time.sleep(seconds)
        return True, f"Waited {seconds}s"

    def disconnect(self):
        if PYBULLET_AVAILABLE and p.isConnected():
            p.disconnect()
        print("[SIM] Simulation disconnected.")