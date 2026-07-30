"""
executor/execution_monitor.py
Runs a task plan step-by-step, verifies each step via vision,
and triggers re-planning via the LLM planner on failure.
"""

from vision.scene_encoder import SceneEncoder, SceneState
from executor.pybullet_sim import PyBulletSim
from planner.llm_planner import LLMPlanner


MAX_REPLAN_ATTEMPTS = 3


class ExecutionMonitor:
    def __init__(self, sim: PyBulletSim, scene_encoder: SceneEncoder, planner: LLMPlanner):
        self.sim = sim
        self.encoder = scene_encoder
        self.planner = planner

    def run(self, goal: str) -> dict:
        """
        Full execution loop:
        1. Plan
        2. Execute step-by-step
        3. Verify via vision after each step
        4. Re-plan on failure (up to MAX_REPLAN_ATTEMPTS)
        Returns execution report.
        """
        print(f"\n{'='*60}")
        print(f"[MONITOR] Starting task: '{goal}'")
        print(f"{'='*60}")

        scene = self.encoder.get_scene_state()
        plan = self.planner.plan(goal, scene)

        if "error" in plan and not plan.get("steps"):
            return self._report(goal, False, [], f"Planning failed: {plan['error']}")

        return self._execute_plan(goal, plan, completed_steps=[])

    def _execute_plan(
        self,
        goal: str,
        plan: dict,
        completed_steps: list[dict],
        replan_count: int = 0
    ) -> dict:
        steps = plan.get("steps", [])
        if not steps:
            return self._report(goal, False, completed_steps, "Plan has no steps")

        print(f"\n[MONITOR] Executing plan ({len(steps)} steps):")
        if plan.get("reasoning"):
            print(f"[MONITOR] Reasoning: {plan['reasoning']}")

        for step in steps:
            skill_id = step.get("skill", "")
            args = step.get("args", {})
            expected_effect = step.get("expected_effect", "")

            print(f"\n[MONITOR] Step {step.get('step', '?')}: {skill_id}({args})")

            # Capture before state
            before_state = self.encoder.get_scene_state()

            # Execute skill
            success, message = self.sim.execute_skill(skill_id, args)
            print(f"[MONITOR] Execution result: {'OK' if success else 'FAIL'} — {message}")

            # Update mock scene if no real sim
            if not success or True:  # always update mock for consistency
                self.encoder.update_mock_after_action(skill_id, args, success)

            # Capture after state
            after_state = self.encoder.get_scene_state()

            # Verify postcondition via vision
            vision_ok, vision_msg = self.encoder.verify_postcondition(
                before_state, after_state, expected_effect
            )
            print(f"[MONITOR] Vision check: {'PASS' if vision_ok else 'FAIL'} — {vision_msg}")

            if success and vision_ok:
                completed_steps.append({
                    "step": step.get("step"),
                    "skill": skill_id,
                    "args": args,
                    "result": message
                })
                print(f"[MONITOR] Step {step.get('step')} COMPLETED.")

            else:
                # Step failed — attempt re-plan
                failure_reason = message if not success else f"Vision check failed: {vision_msg}"
                print(f"\n[MONITOR] FAILURE at step {step.get('step')}: {failure_reason}")

                if replan_count >= MAX_REPLAN_ATTEMPTS:
                    return self._report(
                        goal, False, completed_steps,
                        f"Max re-plan attempts ({MAX_REPLAN_ATTEMPTS}) reached. Last failure: {failure_reason}"
                    )

                print(f"[MONITOR] Requesting re-plan (attempt {replan_count + 1}/{MAX_REPLAN_ATTEMPTS})...")
                current_scene = self.encoder.get_scene_state()
                new_plan = self.planner.replan(
                    original_goal=goal,
                    failed_step=step,
                    failure_reason=failure_reason,
                    scene=current_scene,
                    previous_steps_done=completed_steps
                )

                if "error" in new_plan and not new_plan.get("steps"):
                    return self._report(goal, False, completed_steps, f"Re-planning failed: {new_plan['error']}")

                # Recurse with new plan
                return self._execute_plan(goal, new_plan, completed_steps, replan_count + 1)

        # All steps completed
        print(f"\n[MONITOR] Task '{goal}' COMPLETED successfully!")
        return self._report(goal, True, completed_steps, "All steps completed")

    def _report(self, goal: str, success: bool, steps: list[dict], message: str) -> dict:
        report = {
            "goal": goal,
            "success": success,
            "message": message,
            "steps_completed": len(steps),
            "steps": steps,
        }
        print(f"\n{'='*60}")
        print(f"[MONITOR] FINAL REPORT")
        print(f"  Goal:    {goal}")
        print(f"  Result:  {'SUCCESS' if success else 'FAILURE'}")
        print(f"  Message: {message}")
        print(f"  Steps completed: {len(steps)}")
        print(f"{'='*60}\n")
        return report