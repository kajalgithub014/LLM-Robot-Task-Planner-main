"""
skills/skill_library.py
Defines all robot primitive skills with descriptions, preconditions, and effects.
These get embedded into ChromaDB for RAG retrieval.
"""

SKILLS = [
    {
        "id": "pick",
        "category": "manipulation",
        "description": "Grasp a specified object with the robot gripper. Used when you need to pick up, grab, or lift an object from a surface.",
        "preconditions": ["gripper_empty", "object_reachable", "object_graspable"],
        "effects": ["gripper_holding_object", "object_not_on_surface"],
        "args": {"object": "string — name of the object to pick"},
        "example": "pick(object='red_cup')"
    },
    {
        "id": "place",
        "category": "manipulation",
        "description": "Set down the currently held object at a specified target location or container. Used to deposit, drop, or put an object somewhere.",
        "preconditions": ["gripper_holding_object", "target_reachable"],
        "effects": ["gripper_empty", "object_at_target"],
        "args": {"location": "string — target location or container name"},
        "example": "place(location='bin')"
    },
    {
        "id": "navigate",
        "category": "locomotion",
        "description": "Move the robot base to a specified (x, y) coordinate position in the environment. Used for moving near objects or locations.",
        "preconditions": ["path_not_blocked"],
        "effects": ["robot_at_position"],
        "args": {"x": "float — target x coordinate", "y": "float — target y coordinate"},
        "example": "navigate(x=1.2, y=0.8)"
    },
    {
        "id": "push",
        "category": "manipulation",
        "description": "Push an object along a surface to slide it to a new position. Used when grasping is not possible or object is too large.",
        "preconditions": ["object_reachable", "object_on_surface", "path_clear_for_push"],
        "effects": ["object_at_new_position"],
        "args": {"object": "string — object to push", "direction": "string — direction: left/right/forward/back"},
        "example": "push(object='box', direction='forward')"
    },
    {
        "id": "open_gripper",
        "category": "manipulation",
        "description": "Open the robot gripper to release whatever it is holding.",
        "preconditions": ["gripper_holding_object"],
        "effects": ["gripper_empty"],
        "args": {},
        "example": "open_gripper()"
    },
    {
        "id": "close_gripper",
        "category": "manipulation",
        "description": "Close the robot gripper to grasp an object that the gripper is positioned over.",
        "preconditions": ["gripper_positioned_over_object", "gripper_empty"],
        "effects": ["gripper_holding_object"],
        "args": {},
        "example": "close_gripper()"
    },
    {
        "id": "look_at",
        "category": "perception",
        "description": "Point the robot camera toward a specified object or location to get a clear view for perception.",
        "preconditions": ["object_in_environment"],
        "effects": ["object_in_camera_view"],
        "args": {"target": "string — object name or location to look at"},
        "example": "look_at(target='table')"
    },
    {
        "id": "scan_scene",
        "category": "perception",
        "description": "Rotate the robot camera to scan the full environment and update the internal object map.",
        "preconditions": [],
        "effects": ["scene_map_updated"],
        "args": {},
        "example": "scan_scene()"
    },
    {
        "id": "open_door",
        "category": "interaction",
        "description": "Open a door or drawer by grasping the handle and pulling or pushing it.",
        "preconditions": ["gripper_empty", "door_handle_reachable"],
        "effects": ["door_open", "path_accessible"],
        "args": {"door": "string — door or drawer identifier"},
        "example": "open_door(door='cabinet_door')"
    },
    {
        "id": "stack",
        "category": "manipulation",
        "description": "Place one object on top of another to create a stack.",
        "preconditions": ["gripper_holding_object", "base_object_stable", "base_object_reachable"],
        "effects": ["object_stacked", "gripper_empty"],
        "args": {"on_top_of": "string — the object to stack on"},
        "example": "stack(on_top_of='blue_block')"
    },
    {
        "id": "pour",
        "category": "manipulation",
        "description": "Tilt the currently held container to pour its contents into a target container.",
        "preconditions": ["gripper_holding_container", "target_container_reachable"],
        "effects": ["contents_transferred"],
        "args": {"into": "string — target container name"},
        "example": "pour(into='bowl')"
    },
    {
        "id": "wait",
        "category": "utility",
        "description": "Pause execution for a specified number of seconds. Used when waiting for an event or settling time.",
        "preconditions": [],
        "effects": ["time_elapsed"],
        "args": {"seconds": "float — number of seconds to wait"},
        "example": "wait(seconds=2.0)"
    },
]


def get_skill_document(skill: dict) -> str:
    """Convert a skill dict to a rich text document for embedding."""
    precond_str = ", ".join(skill["preconditions"]) if skill["preconditions"] else "none"
    effects_str = ", ".join(skill["effects"])
    args_str = "; ".join([f"{k}: {v}" for k, v in skill["args"].items()]) if skill["args"] else "none"
    return (
        f"Skill: {skill['id']}\n"
        f"Category: {skill['category']}\n"
        f"Description: {skill['description']}\n"
        f"Preconditions: {precond_str}\n"
        f"Effects: {effects_str}\n"
        f"Arguments: {args_str}\n"
        f"Example: {skill['example']}"
    )


def get_skill_by_id(skill_id: str) -> dict | None:
    return next((s for s in SKILLS if s["id"] == skill_id), None)