"""
planner/llm_planner.py
Uses Claude API as the LLM task planner.
Receives: user goal + scene state + RAG-retrieved skills
Outputs: structured JSON task plan + handles re-planning on failure
"""

import json
import anthropic
from vision.scene_encoder import SceneState
from skills.rag_retriever import SkillRetriever


CLAUDE_MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are an expert robot task planner. Your job is to decompose a natural language goal into a precise sequence of primitive robot skill calls.

Rules:
1. Only use skills from the "Available robot skills" section — never invent new ones.
2. Each step must reference skill arguments exactly as defined.
3. Respect preconditions — if the gripper is empty, you cannot place before picking.
4. Output ONLY valid JSON — no explanation, no markdown, no extra text.
5. If the goal is impossible with available skills or scene objects, return {"error": "reason"}.

Output format:
{
  "goal": "<original goal>",
  "reasoning": "<brief 1-2 sentence plan rationale>",
  "steps": [
    {"step": 1, "skill": "<skill_id>", "args": {<args>}, "expected_effect": "<main effect>"},
    ...
  ]
}"""


class LLMPlanner:
    def __init__(self, retriever: SkillRetriever):
        self.client = anthropic.Anthropic(api_key="")
        self.retriever = retriever
        self.conversation_history = []

    def plan(self, goal: str, scene: SceneState) -> dict:
        """
        Generate a task plan for the given goal and scene state.
        Returns parsed JSON plan dict.
        """
        # Step 1: RAG — retrieve relevant skills
        retrieved_skills = self.retriever.query_skills(
            goal=goal,
            scene_description=scene.describe(),
            top_k=4
        )
        skill_context = self.retriever.format_for_prompt(retrieved_skills)

        # Step 2: Assemble prompt
        user_message = self._build_prompt(goal, scene, skill_context)

        print(f"\n[PLANNER] Planning for goal: '{goal}'")
        print("[PLANNER] Calling Claude API...")

        # Step 3: Call Claude
        response = self.client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}]
        )

        raw = response.content[0].text.strip()
        print(f"[PLANNER] Raw response:\n{raw}\n")

        # Step 4: Parse JSON
        plan = self._parse_plan(raw)
        return plan

    def replan(
        self,
        original_goal: str,
        failed_step: dict,
        failure_reason: str,
        scene: SceneState,
        previous_steps_done: list[dict]
    ) -> dict:
        """
        Re-plan after a step failure. Sends failure context to Claude.
        """
        retrieved_skills = self.retriever.query_skills(
            goal=original_goal,
            scene_description=scene.describe(),
            top_k=5
        )
        skill_context = self.retriever.format_for_prompt(retrieved_skills)

        done_str = json.dumps(previous_steps_done, indent=2) if previous_steps_done else "none"
        failed_str = json.dumps(failed_step, indent=2)

        replan_message = f"""
The original goal was: "{original_goal}"

Steps already completed successfully:
{done_str}

The following step FAILED:
{failed_str}

Failure reason: {failure_reason}

Current scene state after failure:
{scene.describe()}

{skill_context}

Please generate a revised plan to still achieve the original goal, starting from the current scene state. Skip already-completed steps.
""".strip()

        print(f"\n[PLANNER] Re-planning after failure: {failure_reason}")

        response = self.client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": replan_message}]
        )

        raw = response.content[0].text.strip()
        print(f"[PLANNER] Revised plan:\n{raw}\n")
        return self._parse_plan(raw)

    def _build_prompt(self, goal: str, scene: SceneState, skill_context: str) -> str:
        return f"""
Goal: {goal}

Current scene state:
{scene.describe()}

{skill_context}

Generate a step-by-step task plan to achieve the goal.
""".strip()

    def _parse_plan(self, raw: str) -> dict:
        """Safely parse JSON from LLM output."""
        try:
            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            return json.loads(raw.strip())
        except json.JSONDecodeError as e:
            print(f"[PLANNER] JSON parse error: {e}")
            return {
                "error": f"Failed to parse plan: {e}",
                "raw": raw,
                "steps": []
            }