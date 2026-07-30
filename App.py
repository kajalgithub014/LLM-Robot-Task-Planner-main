"""
demo/app.py
Gradio web interface for the Robot Task Planner.
Shows goal input, live execution trace, scene state, and task plan JSON.

Run:
    cd robot_task_planner
    python demo/app.py
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import gradio as gr
from skills.rag_retriever import SkillRetriever
from vision.scene_encoder import SceneEncoder
from executor.pybullet_sim import PyBulletSim
from executor.execution_monitor import ExecutionMonitor
from planner.llm_planner import LLMPlanner
from skills.skill_library import SKILLS


# ── Build system once at startup ───────────────────────────────────────────
retriever = SkillRetriever()
retriever.build_index(force_rebuild=False)
sim = PyBulletSim(gui=False)
scene_encoder = SceneEncoder(simulator=None)
planner = LLMPlanner(retriever=retriever)
monitor = ExecutionMonitor(sim=sim, scene_encoder=scene_encoder, planner=planner)


def run_goal(goal: str):
    """Called by Gradio when user clicks Run."""
    if not goal.strip():
        return "Please enter a goal.", "{}", "{}"

    # Reset scene between runs
    scene_encoder._mock_scene = scene_encoder._build_default_mock_scene()

    # Capture stdout for execution trace
    import io, contextlib
    log_buffer = io.StringIO()
    with contextlib.redirect_stdout(log_buffer):
        report = monitor.run(goal)
    trace = log_buffer.getvalue()

    # Format plan steps nicely
    steps_text = ""
    for step in report.get("steps", []):
        steps_text += f"Step {step['step']}: {step['skill']}({step['args']}) — {step['result']}\n"

    result_summary = (
        f"{'SUCCESS' if report['success'] else 'FAILURE'}\n"
        f"Steps completed: {report['steps_completed']}\n"
        f"Message: {report['message']}\n\n"
        f"{steps_text}"
    )

    return result_summary, trace, json.dumps(report, indent=2)


def get_scene():
    scene = scene_encoder.get_scene_state()
    return scene.describe()


def list_skills():
    lines = []
    for s in SKILLS:
        lines.append(f"• {s['id']} [{s['category']}]: {s['description'][:80]}...")
    return "\n".join(lines)


# ── Gradio UI ───────────────────────────────────────────────────────────────
with gr.Blocks(title="Robot Task Planner") as demo:
    gr.Markdown("## LLM-Powered Robot Task Planner")
    gr.Markdown("Type a natural language goal. The system decomposes it using Claude + RAG, executes it in simulation, and re-plans on failure.")

    with gr.Row():
        with gr.Column(scale=2):
            goal_input = gr.Textbox(
                label="Goal",
                placeholder="e.g. bring the red cup to the bin",
                lines=1
            )
            run_btn = gr.Button("Run", variant="primary")

            result_box = gr.Textbox(label="Execution result", lines=8, interactive=False)
            report_json = gr.JSON(label="Full report JSON")

        with gr.Column(scale=1):
            scene_box = gr.Textbox(
                label="Current scene state",
                value=get_scene(),
                lines=10,
                interactive=False
            )
            refresh_btn = gr.Button("Refresh scene")
            skills_box = gr.Textbox(
                label="Available skills",
                value=list_skills(),
                lines=14,
                interactive=False
            )

    with gr.Accordion("Execution trace (full log)", open=False):
        trace_box = gr.Textbox(label="", lines=20, interactive=False)

    # Example goals
    gr.Examples(
        examples=[
            ["bring the red cup to the bin"],
            ["pick up the blue block and place it on the table"],
            ["scan the scene then move the red cup to the bin"],
            ["stack the blue block on the red cup"],
        ],
        inputs=goal_input
    )

    run_btn.click(
        fn=run_goal,
        inputs=[goal_input],
        outputs=[result_box, trace_box, report_json]
    )
    refresh_btn.click(fn=get_scene, outputs=[scene_box])

if __name__ == "__main__":
    demo.launch(share=False, server_port=7860)