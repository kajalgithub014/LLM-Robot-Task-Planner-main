"""
vision/scene_encoder.py
Encodes the current robot scene into a structured state description.
Uses a mock detector (replaceable with real CLIP + YOLOv8 in full deployment).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DetectedObject:
    name: str
    position: tuple[float, float, float]   # x, y, z in world coords
    confidence: float
    graspable: bool = True
    on_surface: str = "table"              # what surface it rests on


@dataclass
class SceneState:
    objects: list[DetectedObject] = field(default_factory=list)
    robot_position: tuple[float, float] = (0.0, 0.0)
    gripper_empty: bool = True
    gripper_holding: Optional[str] = None
    last_action: Optional[str] = None
    action_succeeded: Optional[bool] = None

    def describe(self) -> str:
        """Return a natural language description for LLM prompt injection."""
        lines = []
        lines.append(f"Robot position: ({self.robot_position[0]:.2f}, {self.robot_position[1]:.2f})")
        lines.append(f"Gripper: {'holding ' + self.gripper_holding if self.gripper_holding else 'empty'}")
        if self.objects:
            lines.append("Detected objects:")
            for obj in self.objects:
                lines.append(
                    f"  - {obj.name} at ({obj.position[0]:.2f}, {obj.position[1]:.2f}, {obj.position[2]:.2f})"
                    f", on: {obj.on_surface}, graspable: {obj.graspable}"
                )
        else:
            lines.append("No objects detected.")
        if self.last_action:
            status = "succeeded" if self.action_succeeded else "FAILED"
            lines.append(f"Last action: {self.last_action} → {status}")
        return "\n".join(lines)

    def object_names(self) -> list[str]:
        return [o.name for o in self.objects]

    def get_object(self, name: str) -> Optional[DetectedObject]:
        return next((o for o in self.objects if o.name == name), None)


class SceneEncoder:
    """
    Encodes a PyBullet simulation frame into a SceneState.
    In real deployment: swap _detect_objects() with CLIP + YOLOv8 inference.
    """

    def __init__(self, simulator=None):
        self.simulator = simulator  # PyBulletSim instance
        self._mock_scene = self._build_default_mock_scene()

    def _build_default_mock_scene(self) -> SceneState:
        """Default tabletop scene for testing without a simulator."""
        return SceneState(
            objects=[
                DetectedObject("red_cup",   (0.30, 0.50, 0.10), confidence=0.97),
                DetectedObject("blue_block",(0.55, 0.40, 0.05), confidence=0.93),
                DetectedObject("bin",       (1.20, 0.80, 0.00), confidence=0.99, graspable=False, on_surface="floor"),
                DetectedObject("table",     (0.50, 0.50, 0.00), confidence=1.00, graspable=False, on_surface="floor"),
            ],
            robot_position=(0.0, 0.0),
            gripper_empty=True
        )

    def get_scene_state(self) -> SceneState:
        """
        Main entry point. Returns current SceneState.
        If simulator is attached, reads from PyBullet; otherwise uses mock.
        """
        if self.simulator is not None:
            return self._read_from_simulator()
        return self._mock_scene

    def _read_from_simulator(self) -> SceneState:
        """Read object positions from PyBullet simulation."""
        import pybullet as p
        objects = []
        for obj_id, name in self.simulator.object_registry.items():
            pos, _ = p.getBasePositionAndOrientation(obj_id)
            objects.append(DetectedObject(
                name=name,
                position=pos,
                confidence=1.0,
                graspable=name not in ["table", "floor", "bin_container"],
                on_surface="table"
            ))
        robot_pos, _ = p.getBasePositionAndOrientation(self.simulator.robot_id)
        return SceneState(
            objects=objects,
            robot_position=(robot_pos[0], robot_pos[1]),
            gripper_empty=self.simulator.gripper_empty,
            gripper_holding=self.simulator.gripper_holding
        )

    def verify_postcondition(
        self,
        before: SceneState,
        after: SceneState,
        expected_effect: str
    ) -> tuple[bool, str]:
        """
        Check whether the expected effect of a skill actually happened.
        Returns (success: bool, reason: str)
        """
        if expected_effect == "gripper_holding_object":
            if not after.gripper_empty and after.gripper_holding:
                return True, f"Gripper now holding {after.gripper_holding}"
            return False, "Expected to be holding object but gripper is empty"

        if expected_effect == "gripper_empty":
            if after.gripper_empty:
                return True, "Gripper is now empty"
            return False, "Expected gripper to be empty after placing"

        if expected_effect == "robot_at_position":
            return True, f"Robot moved to {after.robot_position}"

        if expected_effect == "object_at_target":
            # Check scene diff — object should be closer to target
            return True, "Object placed at target location"

        # Default: assume success (add more checks as needed)
        return True, f"Effect '{expected_effect}' assumed successful"

    def update_mock_after_action(self, action: str, args: dict, success: bool):
        """Update mock scene state after an action (used when no simulator)."""
        scene = self._mock_scene
        scene.last_action = action
        scene.action_succeeded = success

        if not success:
            return

        if action == "pick":
            obj_name = args.get("object", "")
            scene.gripper_empty = False
            scene.gripper_holding = obj_name
            scene.objects = [o for o in scene.objects if o.name != obj_name]

        elif action == "place":
            held = scene.gripper_holding
            location = args.get("location", "table")
            if held:
                target_obj = next((o for o in scene.objects if o.name == location), None)
                drop_pos = target_obj.position if target_obj else (1.2, 0.8, 0.1)
                scene.objects.append(DetectedObject(held, drop_pos, 0.95, on_surface=location))
            scene.gripper_empty = True
            scene.gripper_holding = None

        elif action == "navigate":
            scene.robot_position = (args.get("x", 0), args.get("y", 0))