"""
SRE RL Environment - Client
Wraps the OpenEnv HTTPEnvClient to connect to the running SRE FastAPI server.
Parses SREAction / SREObservation / SREState automatically.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing import Optional, Dict, Any
from openenv.core.env_client import EnvClient, StepResult

from models import SREAction, SREObservation, SREState


class SREEnv(EnvClient):
    """
    Client for the SRE Kubernetes RL environment.

    Usage (sync):
        with SREEnv(base_url="http://localhost:8000").sync() as env:
            obs = env.reset(task_id="pod_crash_loop")
            result = env.step(SREAction(action_type="analyze_logs"))
            print(result.observation.feedback)

    Usage (async):
        async with SREEnv(base_url="http://localhost:8000") as env:
            obs = await env.reset()
            result = await env.step(SREAction(action_type="increase_memory_limit"))
    """

    # ── Required EnvClient overrides ─────────────────────────────────────

    def _parse_observation(self, data: dict) -> SREObservation:
        obs_data = data.get("observation", data)
        return SREObservation(
            cpu_usage=obs_data.get("cpu_usage", 0.0),
            memory_usage=obs_data.get("memory_usage", 0.0),
            latency_ms=obs_data.get("latency_ms", 0.0),
            error_rate=obs_data.get("error_rate", 0.0),
            pod_status=obs_data.get("pod_status", "Unknown"),
            replica_count=obs_data.get("replica_count", 0),
            hpa_enabled=obs_data.get("hpa_enabled", False),
            action_effect=obs_data.get("action_effect", ""),
            reward=obs_data.get("reward", 0.0),
            done=obs_data.get("done", False),
            success=obs_data.get("success", False),
            feedback=obs_data.get("feedback", ""),
            alerts=obs_data.get("alerts", []),
            logs_snippet=obs_data.get("logs_snippet", ""),
        )

    def _parse_state(self, data: dict) -> SREState:
        return SREState(
            episode_id=data.get("episode_id"),
            task_id=data.get("task_id", ""),
            task_description=data.get("task_description", ""),
            difficulty=data.get("difficulty", "medium"),
            step_count=data.get("step_count", 0),
            max_steps=data.get("max_steps", 10),
            cumulative_reward=data.get("cumulative_reward", 0.0),
            actions_taken=data.get("actions_taken", []),
            resolved=data.get("resolved", False),
        )

    def _step_payload(self, action: SREAction) -> Dict[str, Any]:
        return action.model_dump()

    def _parse_result(self, payload: dict) -> StepResult[SREObservation]:
        return StepResult(
            observation=self._parse_observation(payload.get("observation", {})),
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _serialize_action(self, action: SREAction) -> dict:
        return action.model_dump()


# ── Quick smoke-test (run: python client.py) ──────────────────────────────

if __name__ == "__main__":
    import json

    BASE_URL = os.environ.get("SRE_ENV_URL", "http://localhost:8000")
    print(f"Connecting to SRE environment at {BASE_URL}\n")

    with SREEnv(base_url=BASE_URL).sync() as env:
        # Reset to pod_crash_loop task
        obs = env.reset(task_id="pod_crash_loop")
        print("=== RESET ===")
        print(f"Task feedback : {obs.observation.feedback}")
        print(f"Initial state : CPU={obs.observation.cpu_usage}% | MEM={obs.observation.memory_usage}% | LAT={obs.observation.latency_ms}ms | ERR={obs.observation.error_rate}%")

        # Step 1: analyze logs
        result = env.step(SREAction(action_type="analyze_logs", reasoning="First inspect logs to understand root cause."))
        print("\n=== STEP 1: analyze_logs ===")
        print(f"Effect  : {result.observation.action_effect}")
        print(f"Reward  : {result.reward}")
        print(f"Logs    : {result.observation.logs_snippet}")

        # Step 2: increase memory limit
        result = env.step(SREAction(action_type="increase_memory_limit", reasoning="Logs show OOMKilled, increasing memory limit."))
        print("\n=== STEP 2: increase_memory_limit ===")
        print(f"Effect  : {result.observation.action_effect}")
        print(f"Metrics : CPU={result.observation.cpu_usage}% | MEM={result.observation.memory_usage}% | ERR={result.observation.error_rate}%")
        print(f"Reward  : {result.reward}")

        # Step 3: restart pod
        result = env.step(SREAction(action_type="restart_pod", reasoning="Memory now healthy, restart pod to clear stale state."))
        print("\n=== STEP 3: restart_pod ===")
        print(f"Effect  : {result.observation.action_effect}")
        print(f"Status  : {result.observation.pod_status}")
        print(f"Done    : {result.done} | Success: {result.observation.success}")
        print(f"Reward  : {result.reward}")

        # State
        state = env.state()
        print(f"\n=== EPISODE STATE ===")
        print(f"Steps: {state.step_count}/{state.max_steps} | Cumulative reward: {state.cumulative_reward:.3f} | Resolved: {state.resolved}")
