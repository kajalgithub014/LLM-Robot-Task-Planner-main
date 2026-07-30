"""
main.py
Entry point for the LLM-Powered Robot Task Planner.
Wires up all components and runs end-to-end for a given goal.

Usage:
    python main.py                          # runs default demo goal
    python main.py "put the blue block in the bin"
"""

import sys
import os
import sys
sys.path.append("C:/Program Files/Webots/lib/controller/python")
# Make sure all modules are importable
sys.path.insert(0, os.path.dirname(__file__))

from skills.skill_library import SKILLS
from skills.rag_retriever import SkillRetriever
from vision.scene_encoder import SceneEncoder
from executor.webots_sim import WebotsSim as PyBulletSim  # swapped to Webots
from executor.execution_monitor import ExecutionMonitor
from planner.llm_planner import LLMPlanner


def build_system(use_gui: bool = False) -> ExecutionMonitor:
    """Initialize and wire all system components."""

    print("\n[MAIN] Initializing Robot Task Planner System...")
    print(f"[MAIN] Skills in library: {len(SKILLS)}")

    # 1. RAG skill retriever
    retriever = SkillRetriever()
    retriever.build_index(force_rebuild=False)

    # 2. Simulation
    sim = PyBulletSim()

    # 3. Vision / scene encoder (pass sim=sim for real PyBullet reads)
    scene_encoder = SceneEncoder(simulator=None)  # None = mock mode

    # 4. LLM planner (Claude API)
    planner = LLMPlanner(retriever=retriever)

    # 5. Execution monitor — ties everything together
    monitor = ExecutionMonitor(sim=sim, scene_encoder=scene_encoder, planner=planner)

    print("[MAIN] System ready.\n")
    return monitor


def run_demo(goal: str = "bring the red cup to the bin"):
    monitor = build_system(use_gui=False)
    report = monitor.run(goal)
    return report


def run_evaluation():
    """
    Run a batch of test goals and report success rate.
    Good for portfolio results section.
    """
    test_goals = [
        "bring the red cup to the bin",
        "pick up the blue block and place it on the table",
        "scan the scene and then move the red cup to the bin",
        "stack the blue block on the red cup",
        "navigate to the bin and drop anything you are holding",
    ]

    monitor = build_system(use_gui=False)
    results = []

    for goal in test_goals:
        print(f"\n{'#'*60}")
        print(f"# TEST: {goal}")
        print(f"{'#'*60}")
        report = monitor.run(goal)
        results.append({
            "goal": goal,
            "success": report["success"],
            "steps_completed": report["steps_completed"]
        })
        # Reset mock scene between tests
        monitor.encoder._mock_scene = monitor.encoder._build_default_mock_scene()

    # Print summary table
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    successes = sum(1 for r in results if r["success"])
    print(f"Success rate: {successes}/{len(results)} ({100*successes//len(results)}%)\n")
    for r in results:
        status = "PASS" if r["success"] else "FAIL"
        print(f"  [{status}] {r['goal']}")
        print(f"         steps completed: {r['steps_completed']}")
    print("="*60)

    return results


if __name__ == "__main__":
    if len(sys.argv) > 1:
        goal = " ".join(sys.argv[1:])
        run_demo(goal)
    elif "--eval" in sys.argv:
        run_evaluation()
    else:
        run_demo("bring the red cup to the bin")
