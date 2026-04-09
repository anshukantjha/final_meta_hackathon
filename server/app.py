"""
SRE RL Environment - FastAPI Server
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openenv.core.env_server import create_fastapi_app
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from models import SREAction, SREObservation, TASKS, VALID_ACTIONS
from server.environment import SREEnvironment

# ── Module-level env instance shared by all custom endpoints ──────────────
_env = SREEnvironment()

# ── Pass the CLASS to OpenEnv (it manages its own instance internally) ────
app: FastAPI = create_fastapi_app(SREEnvironment, SREAction, SREObservation)


@app.get("/tasks")
async def list_tasks():
    return JSONResponse({
        "tasks": [
            {
                "id": t["id"],
                "description": t["description"],
                "difficulty": t["difficulty"],
                "max_steps": t["max_steps"],
            }
            for t in TASKS.values()
        ],
        "valid_actions": VALID_ACTIONS,
    })


@app.get("/grader")
async def grader():
    state = _env.state
    if not state.episode_id:
        return JSONResponse({"score": 0.0, "reason": "No active episode"})

    max_possible = 1.0 + state.max_steps * 0.05
    score = min(1.0, max(0.0, state.cumulative_reward / max(max_possible, 0.01)))

    return JSONResponse({
        "score": round(score, 4),
        "cumulative_reward": state.cumulative_reward,
        "steps_taken": state.step_count,
        "resolved": state.resolved,
        "task_id": state.task_id,
    })


@app.get("/baseline")
async def baseline():
    results = {}
    oracle_plans = {
        "pod_crash_loop":    ["analyze_logs", "increase_memory_limit", "restart_pod"],
        "high_latency":      ["check_metrics", "enable_hpa", "scale_replicas_up", "increase_cpu_limit"],
        "node_out_of_memory":["analyze_logs", "drain_node", "add_node", "apply_resource_quota"],
    }

    for task_id, plan in oracle_plans.items():
        _env.reset(task_id=task_id)
        total_reward = 0.0
        steps = 0
        result = None
        for act in plan:
            result = _env.step(SREAction(action_type=act, reasoning="oracle"))
            total_reward += result.reward
            steps += 1
            if result.done:
                break
        results[task_id] = {
            "steps": steps,
            "total_reward": round(total_reward, 3),
            "resolved": result.success if result else False,
        }

    return JSONResponse({"baseline_results": results})


@app.get("/health")
async def health():
    return {"status": "ok", "env": "sre-k8s-env"}