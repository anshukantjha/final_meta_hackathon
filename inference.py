"""
SRE RL Environment - Inference / LLM Agent
Iterates over all 3 SRE tasks using an LLM (OpenAI-compatible API or HuggingFace Qwen).
Outputs the required OpenEnv hackathon stdout format:
  [START] task=<id> env=sre-k8s-env model=<model>
  [STEP]  step=<n> action=<json> reward=<r> done=<bool> error=<msg|null>
  [END]   success=<bool> steps=<n> score=<0.000> rewards=<r1,r2,...>
"""

import os
import json
import argparse
import time
from typing import Optional

import requests
from openai import OpenAI

from client import SREEnv
from models import SREAction, TASKS, VALID_ACTIONS, SREObservation

# ─── Configuration ────────────────────────────────────────────────────────
ENV_URL    = os.environ.get("SRE_ENV_URL",   "http://localhost:8000")
MODEL_NAME = os.environ.get("MODEL_NAME",    "gpt-4o-mini")
API_BASE   = os.environ.get("API_BASE_URL",  "https://api.openai.com/v1")
API_KEY    = os.environ.get("OPENAI_API_KEY", "")
HF_TOKEN   = os.environ.get("HF_TOKEN", "")

# If HF_TOKEN is present, switch to HuggingFace Inference API with Qwen
if HF_TOKEN:
    API_BASE   = "https://huggingface.co/Qwen/Qwen2.5-72B-Instruct"
    API_KEY    = HF_TOKEN
    MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")


# ─── System prompt ────────────────────────────────────────────────────────
SYSTEM_PROMPT = f"""You are an expert Site Reliability Engineer (SRE) operating a Kubernetes cluster.
You will be given a cluster incident description and current metrics.
Your job is to diagnose the problem and take remediation actions step by step.

Available actions (choose EXACTLY one per step):
{json.dumps(VALID_ACTIONS, indent=2)}

Rules:
- Always reason about root cause before acting.
- Prefer targeted fixes (e.g., increase_memory_limit for OOMKill) over blunt ones (restart_pod without fixing root cause).
- Use analyze_logs or check_metrics first when uncertain.
- Stop when the incident is resolved (done=true).
- you are always supposed to perform different actions in different steps, you should not repeat the same action thrice in a row.
Respond ONLY with valid JSON in this exact format:
{{
  "action_type": "<one of the valid actions>",
  "parameters": {{}},
  "reasoning": "<1-2 sentence chain of thought>"
}}
"""


# ─── LLM call ─────────────────────────────────────────────────────────────

def call_llm(messages: list) -> dict:
    """Call LLM and parse the JSON action response."""
    client = OpenAI(api_key=API_KEY, base_url=API_BASE)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=300,
        temperature=0.2,
    )
    raw = response.choices[0].message.content.strip()

    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: extract action_type from text
        for act in VALID_ACTIONS:
            if act in raw:
                return {"action_type": act, "parameters": {}, "reasoning": raw[:200]}
        return {
            "action_type": "analyze_logs",
            "parameters": {},
            "reasoning": "Failed to parse LLM response, defaulting to log analysis.",
        }


# ─── Single task run ──────────────────────────────────────────────────────

def run_task(env: SREEnv, task_id: str) -> dict:
    """Run one full episode for a task. Returns result summary."""

    # env.reset() returns a StepResult-like object; .observation is the SREObservation
    reset_result = env.reset(task_id=task_id)
    initial_obs: SREObservation = reset_result.observation

    task_desc = initial_obs.feedback
    rewards   = []
    done      = False
    step      = 0
    success   = False
    error_msg = None
    reward    = 0.0

    # Conversation history for multi-turn LLM
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"INCIDENT: {task_desc}\n\n"
                f"Current metrics:\n"
                f"CPU={initial_obs.cpu_usage}% | MEM={initial_obs.memory_usage}% | "
                f"LAT={initial_obs.latency_ms}ms | ERR={initial_obs.error_rate}%\n"
                f"Pod status: {initial_obs.pod_status} | Replicas: {initial_obs.replica_count}"
            ),
        },
    ]

    # ── Required stdout: [START] ──────────────────────────────────────────
    print(f"[START] task={task_id} env=sre-k8s-env model={MODEL_NAME}")

    state    = env.state()
    max_steps = state.max_steps

    while not done and step < max_steps:
        step += 1

        # LLM decides action
        try:
            action_dict = call_llm(messages)
            action = SREAction(
                action_type=action_dict.get("action_type", "no_op"),
                parameters=action_dict.get("parameters", {}),
                reasoning=action_dict.get("reasoning", ""),
            )
        except Exception as e:
            error_msg = str(e)
            action = SREAction(action_type="no_op", reasoning="LLM call failed.")
            action_dict = {"action_type": "no_op", "parameters": {}, "reasoning": error_msg}

        # Step the environment
        try:
            result  = env.step(action)
            obs     = result.observation      # SREObservation
            done    = result.done
            reward  = result.reward if result.reward is not None else 0.0
            success = obs.success
            rewards.append(round(reward, 4))
            error_msg = None
        except Exception as e:
            error_msg = str(e)
            rewards.append(0.0)
            done = True

        # ── Required stdout: [STEP] ───────────────────────────────────────
        action_json = json.dumps({"action_type": action.action_type})
        print(
            f"[STEP] step={step} action={action_json} "
            f"reward={reward:.2f} done={str(done).lower()} error={error_msg}"
        )

        if not done:
            # Update conversation with observation
            assistant_msg  = json.dumps(action_dict)
            user_followup  = (
                f"Result: {obs.action_effect}\n"
                f"Metrics: CPU={obs.cpu_usage}% | MEM={obs.memory_usage}% | "
                f"LAT={obs.latency_ms}ms | ERR={obs.error_rate}%\n"
                f"Pod: {obs.pod_status} | Replicas: {obs.replica_count}\n"
                f"Alerts: {', '.join(obs.alerts) if obs.alerts else 'none'}\n"
                f"Feedback: {obs.feedback}"
            )
            messages.append({"role": "assistant", "content": assistant_msg})
            messages.append({"role": "user",      "content": user_followup})

    # Compute final score from grader endpoint
    try:
        grader_resp = requests.get(f"{ENV_URL}/grader", timeout=5)
        score = grader_resp.json().get("score", 0.0)
    except Exception:
        score = max(0.0, min(1.0, sum(rewards) / max(len(rewards), 1)))

    rewards_str = ",".join(str(r) for r in rewards)

    # ── Required stdout: [END] ────────────────────────────────────────────
    print(
        f"[END] success={str(success).lower()} steps={step} "
        f"score={score:.3f} rewards={rewards_str}"
    )

    return {
        "task_id": task_id,
        "success": success,
        "steps":   step,
        "score":   score,
        "rewards": rewards,
    }


# ─── Main: iterate all 3 tasks ────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SRE RL Environment - LLM Inference Agent")
    parser.add_argument("--url",   default=ENV_URL,             help="Environment base URL")
    parser.add_argument("--tasks", nargs="*", default=list(TASKS.keys()), help="Task IDs to run")
    args = parser.parse_args()

    print(f"# SRE RL Environment - Inference Run")
    print(f"# Model: {MODEL_NAME} | API: {API_BASE}")
    print(f"# Tasks: {args.tasks}\n")

    all_results = []

    with SREEnv(base_url=args.url).sync() as env:
        for task_id in args.tasks:
            if task_id not in TASKS:
                print(f"[WARN] Unknown task '{task_id}', skipping.")
                continue
            print(f"\n{'='*60}")
            result = run_task(env, task_id)
            all_results.append(result)
            time.sleep(1)  # Brief pause between tasks

    # Summary
    print(f"\n{'='*60}")
    print("# SUMMARY")
    for r in all_results:
        status = "RESOLVED" if r["success"] else "FAIL"
        print(f"  {r['task_id']:30s} {status}  score={r['score']:.3f}  steps={r['steps']}")

    avg_score = sum(r["score"] for r in all_results) / max(len(all_results), 1)
    print(f"\n  Average score: {avg_score:.3f}")


if __name__ == "__main__":
    main()