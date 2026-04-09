"""
SRE RL Environment - Core Simulation Engine
Simulates Kubernetes cluster state and rewards SRE actions virtually.
No real k8s cluster required – all state transitions are modeled analytically.
"""

import uuid
import random
import copy
from typing import Optional

from openenv.core.env_server import Environment
from models import SREAction, SREObservation, SREState, TASKS, VALID_ACTIONS


# ─────────────────────────────────────────────
# Reward constants
# ─────────────────────────────────────────────
REWARD_TASK_SOLVED        =  1.0
REWARD_METRIC_IMPROVED    =  0.15
REWARD_METRIC_WORSENED    = -0.20
REWARD_INVALID_ACTION     = -0.30
REWARD_IRRELEVANT_ACTION  = -0.10
REWARD_INFO_ACTION        =  0.02   # analyze_logs / check_metrics
REWARD_STEP_PENALTY       = -0.05   # Encourage efficiency
REWARD_TIMEOUT_PENALTY    = -0.50


class SREEnvironment(Environment):
    """
    Simulated SRE Kubernetes environment.

    State transitions model realistic effects of SRE remediation actions
    on CPU, memory, latency, error rate, replica count, and pod status.
    Small Gaussian noise is added each step to simulate a live cluster.
    """

    def __init__(self):
        super().__init__()
        self._state = SREState()
        self._metrics: dict = {}
        self._task_config: dict = {}

    # ─── OpenEnv interface ────────────────────────────────────────────────

    def reset(self, task_id: Optional[str] = None) -> SREObservation:
        """Start a new episode. Randomly picks a task if none specified."""
        if task_id is None or task_id not in TASKS:
            task_id = random.choice(list(TASKS.keys()))

        cfg = TASKS[task_id]
        self._task_config = cfg
        self._metrics = copy.deepcopy(cfg["initial_state"])

        self._state = SREState(
            episode_id=str(uuid.uuid4()),
            task_id=task_id,
            task_description=cfg["description"],
            difficulty=cfg["difficulty"],
            step_count=0,
            max_steps=cfg["max_steps"],
            cumulative_reward=0.0,
            actions_taken=[],
            resolved=False,
        )

        return self._build_observation(
            action_effect="Episode started. Cluster anomaly detected.",
            reward=0.0,
            done=False,
            feedback=f"[TASK] {cfg['description']}",
        )

    def step(self, action: SREAction) -> SREObservation:
        """Apply an action and return the new observation + reward."""
        if self._state.episode_id is None:
            raise RuntimeError("Call reset() before step().")

        self._state.step_count += 1
        self._state.actions_taken.append(action.action_type)

        # Validate action
        if action.action_type not in VALID_ACTIONS:
            reward = REWARD_INVALID_ACTION
            obs = self._build_observation(
                action_effect=f"Unknown action '{action.action_type}'. No effect.",
                reward=reward,
                done=False,
                feedback=f"Invalid action. Valid actions: {VALID_ACTIONS}",
            )
            self._state.cumulative_reward += reward
            return obs

        # Add step penalty for efficiency
        base_reward = REWARD_STEP_PENALTY

        # Apply action → mutate self._metrics
        effect, extra_reward, alerts = self._apply_action(action)
        base_reward += extra_reward

        # Add stochastic cluster noise (simulates real-world jitter)
        self._add_noise()

        # Check termination
        done, success, terminal_reward, terminal_msg = self._check_terminal()
        base_reward += terminal_reward

        self._state.cumulative_reward += base_reward
        self._state.resolved = success

        feedback_parts = [effect]
        if terminal_msg:
            feedback_parts.append(terminal_msg)
        feedback = " | ".join(feedback_parts)

        return self._build_observation(
            action_effect=effect,
            reward=round(base_reward, 3),
            done=done,
            success=success,
            feedback=feedback,
            alerts=alerts,
        )
   
    @property
    def state(self) -> SREState:
        return self._state

    # ─── Action simulation ─────────────────────────────────────────────────

    def _apply_action(self, action: SREAction) -> tuple[str, float, list]:
        """
        Returns (effect_description, reward_delta, alerts).
        Each action has task-aware effects on the metric dict.
        """
        m = self._metrics
        task = self._state.task_id
        a = action.action_type
        alerts = []

        # ── Info-only actions ──
        if a == "analyze_logs":
            log = self._generate_logs()
            self._last_logs = log
            return (f"Fetched logs: {log[:80]}...", REWARD_INFO_ACTION, alerts)

        if a == "check_metrics":
            summary = (
                f"CPU={m['cpu_usage']:.1f}% | MEM={m['memory_usage']:.1f}% | "
                f"LAT={m['latency_ms']:.0f}ms | ERR={m['error_rate']:.1f}%"
            )
            return (f"Metrics: {summary}", REWARD_INFO_ACTION, alerts)

        if a == "no_op":
            return ("No action taken.", REWARD_IRRELEVANT_ACTION, alerts)

        # ── Memory actions ──
        if a == "increase_memory_limit":
            if m["memory_usage"] > 85:
                m["memory_usage"] = max(m["memory_usage"] - random.uniform(15, 25), 40)
                m["error_rate"] = max(m["error_rate"] - random.uniform(10, 20), 0)
                if m["pod_status"] == "CrashLoopBackOff":
                    m["pod_status"] = "Running"
                return ("Memory limit increased. OOMKill pressure relieved.", REWARD_METRIC_IMPROVED * 2, alerts)
            else:
                alerts.append("WARNING: Memory already within limits. Wasteful change.")
                return ("Memory limit increased but memory was already healthy.", REWARD_IRRELEVANT_ACTION, alerts)

        if a == "evict_low_priority_pods":
            if m["memory_usage"] > 85:
                m["memory_usage"] = max(m["memory_usage"] - random.uniform(10, 18), 50)
                alerts.append("INFO: Best-effort pods evicted to reclaim memory.")
                return ("Low-priority pods evicted. Node memory pressure reduced.", REWARD_METRIC_IMPROVED, alerts)
            return ("No low-priority pods to evict. Wasted step.", REWARD_IRRELEVANT_ACTION, alerts)

        # ── CPU / scaling actions ──
        if a == "increase_cpu_limit":
            if m["cpu_usage"] > 80:
                m["cpu_usage"] = max(m["cpu_usage"] - random.uniform(10, 20), 30)
                m["latency_ms"] = max(m["latency_ms"] - random.uniform(100, 400), 80)
                return ("CPU limit increased. Request processing improved.", REWARD_METRIC_IMPROVED, alerts)
            return ("CPU already within healthy range. Unnecessary change.", REWARD_IRRELEVANT_ACTION, alerts)

        if a == "scale_replicas_up":
            if m["cpu_usage"] > 70 or m["latency_ms"] > 500:
                m["replica_count"] = m["replica_count"] + 2
                m["cpu_usage"] = max(m["cpu_usage"] - random.uniform(15, 30), 20)
                m["latency_ms"] = max(m["latency_ms"] - random.uniform(200, 800), 80)
                m["error_rate"] = max(m["error_rate"] - random.uniform(5, 15), 0)
                return (f"Scaled up to {m['replica_count']} replicas. Load distributed.", REWARD_METRIC_IMPROVED * 1.5, alerts)
            alerts.append("WARNING: Scaling up when not under load wastes resources.")
            m["replica_count"] += 1
            return ("Scaled up replicas but system was not under load.", REWARD_IRRELEVANT_ACTION, alerts)

        if a == "scale_replicas_down":
            if m["replica_count"] > 1 and m["cpu_usage"] < 30:
                m["replica_count"] = max(m["replica_count"] - 1, 1)
                return (f"Scaled down to {m['replica_count']} replicas (rightsize).", REWARD_METRIC_IMPROVED * 0.5, alerts)
            alerts.append("DANGER: Scaling down under load will worsen latency!")
            m["cpu_usage"] = min(m["cpu_usage"] + random.uniform(10, 20), 100)
            m["latency_ms"] = m["latency_ms"] * random.uniform(1.1, 1.4)
            return ("Scaled down replicas inappropriately. Latency worsened.", REWARD_METRIC_WORSENED, alerts)

        if a == "enable_hpa":
            if not m["hpa_enabled"]:
                m["hpa_enabled"] = True
                # HPA kicks in and auto-scales
                if m["cpu_usage"] > 70:
                    m["replica_count"] += 2
                    m["cpu_usage"] = max(m["cpu_usage"] - 20, 30)
                    m["latency_ms"] = max(m["latency_ms"] - 300, 80)
                return ("HPA enabled. Autoscaling now active.", REWARD_METRIC_IMPROVED, alerts)
            return ("HPA was already enabled.", REWARD_IRRELEVANT_ACTION, alerts)

        if a == "disable_hpa":
            if m["hpa_enabled"]:
                m["hpa_enabled"] = False
                return ("HPA disabled.", 0.0, alerts)
            return ("HPA was not enabled.", REWARD_IRRELEVANT_ACTION, alerts)

        # ── Pod actions ──
        if a == "restart_pod":
            m["pod_status"] = "Running"
            m["error_rate"] = max(m["error_rate"] - random.uniform(5, 15), 0)
            # But if root cause not fixed, it may OOM again
            if m["memory_usage"] > 90:
                alerts.append("WARNING: Root cause (high memory) not fixed – pod may crash again.")
                m["pod_status"] = "CrashLoopBackOff"
                return ("Pod restarted but OOMKill risk persists (root cause unresolved).", REWARD_METRIC_WORSENED * 0.5, alerts)
            return ("Pod restarted successfully. Transient issue cleared.", REWARD_METRIC_IMPROVED * 0.5, alerts)

        if a == "rollback_deployment":
            prev_mem = m["memory_usage"]
            m["memory_usage"] = max(m["memory_usage"] - random.uniform(20, 35), 30)
            m["cpu_usage"] = max(m["cpu_usage"] - random.uniform(15, 25), 20)
            m["error_rate"] = max(m["error_rate"] - random.uniform(20, 40), 0)
            m["latency_ms"] = max(m["latency_ms"] - random.uniform(500, 1500), 80)
            m["pod_status"] = "Running"
            return (f"Deployment rolled back. Metrics restored (mem {prev_mem:.0f}%→{m['memory_usage']:.0f}%).", REWARD_METRIC_IMPROVED * 2, alerts)

        # ── Node actions ──
        if a == "drain_node":
            if task == "node_out_of_memory" or m["memory_usage"] > 90:
                m["memory_usage"] = max(m["memory_usage"] - random.uniform(20, 30), 40)
                m["pod_status"] = "Running"
                m["replica_count"] = max(m["replica_count"], 2)
                alerts.append("INFO: Pods rescheduled to healthy nodes.")
                return ("Node drained and cordoned. Pods rescheduled.", REWARD_METRIC_IMPROVED * 1.5, alerts)
            return ("Draining a healthy node is disruptive and unnecessary.", REWARD_METRIC_WORSENED * 0.5, alerts)

        if a == "add_node":
            m["cpu_usage"] = max(m["cpu_usage"] - random.uniform(20, 35), 20)
            m["memory_usage"] = max(m["memory_usage"] - random.uniform(15, 25), 30)
            m["latency_ms"] = max(m["latency_ms"] - random.uniform(200, 600), 80)
            alerts.append("INFO: New node provisioned and joined cluster.")
            return ("New node added. Cluster capacity expanded.", REWARD_METRIC_IMPROVED * 1.5, alerts)

        if a == "apply_resource_quota":
            m["memory_usage"] = max(m["memory_usage"] - random.uniform(5, 15), 40)
            m["cpu_usage"] = max(m["cpu_usage"] - random.uniform(5, 10), 25)
            return ("Resource quota applied to namespace. Runaway pods constrained.", REWARD_METRIC_IMPROVED, alerts)

        return ("Action applied.", 0.0, alerts)

    # ─── Noise simulation ──────────────────────────────────────────────────

    def _add_noise(self):
        """Add small Gaussian noise to simulate live cluster dynamics."""
        m = self._metrics
        m["cpu_usage"] = max(0.0, min(100.0, m["cpu_usage"] + random.gauss(0, 1.5)))
        m["memory_usage"] = max(0.0, min(100.0, m["memory_usage"] + random.gauss(0, 0.8)))
        m["latency_ms"] = max(10.0, m["latency_ms"] + random.gauss(0, 15))
        m["error_rate"] = max(0.0, min(100.0, m["error_rate"] + random.gauss(0, 0.5)))

    # ─── Terminal condition check ──────────────────────────────────────────

    def _check_terminal(self) -> tuple[bool, bool, float, str]:
        """Returns (done, success, reward_delta, message)."""
        m = self._metrics
        target = self._task_config.get("target_state", {})

        # Check timeout
        if self._state.step_count >= self._state.max_steps:
            return True, False, REWARD_TIMEOUT_PENALTY, "Episode timed out. SLA breached."

        # Check success criteria
        checks = []

        if "memory_usage_max" in target:
            checks.append(m["memory_usage"] <= target["memory_usage_max"])
        if "cpu_usage_max" in target:
            checks.append(m["cpu_usage"] <= target["cpu_usage_max"])
        if "latency_ms_max" in target:
            checks.append(m["latency_ms"] <= target["latency_ms_max"])
        if "error_rate_max" in target:
            checks.append(m["error_rate"] <= target["error_rate_max"])
        if "pod_status" in target:
            checks.append(m["pod_status"] == target["pod_status"])
        if "replica_count_min" in target:
            checks.append(m["replica_count"] >= target["replica_count_min"])

        if checks and all(checks):
            efficiency_bonus = max(0.0, (self._state.max_steps - self._state.step_count) * 0.05)
            return True, True, REWARD_TASK_SOLVED + efficiency_bonus, "✅ All SLOs restored. Incident resolved!"

        return False, False, 0.0, ""

    # ─── Helpers ───────────────────────────────────────────────────────────

    def _build_observation(
        self,
        action_effect: str,
        reward: float,
        done: bool,
        success: bool = False,
        feedback: str = "",
        alerts: list = None,
    ) -> SREObservation:
        m = self._metrics
        return SREObservation(
            cpu_usage=round(m.get("cpu_usage", 0), 2),
            memory_usage=round(m.get("memory_usage", 0), 2),
            latency_ms=round(m.get("latency_ms", 0), 2),
            error_rate=round(m.get("error_rate", 0), 2),
            pod_status=m.get("pod_status", "Unknown"),
            replica_count=m.get("replica_count", 0),
            hpa_enabled=m.get("hpa_enabled", False),
            action_effect=action_effect,
            reward=reward,
            done=done,
            success=success,
            feedback=feedback,
            alerts=alerts or [],
            logs_snippet=getattr(self, "_last_logs", ""),
        )

    def _generate_logs(self) -> str:
        m = self._metrics
        task = self._state.task_id
        if task == "pod_crash_loop":
            return (
                f"[api-server-7d9f] OOMKilled: container exceeded memory limit. "
                f"Last 5 restarts in 10min. Memory={m['memory_usage']:.0f}%"
            )
        elif task == "high_latency":
            return (
                f"[checkout-service] WARN: DB query timeout 3800ms. "
                f"Thread pool saturated. CPU={m['cpu_usage']:.0f}%"
            )
        elif task == "node_out_of_memory":
            return (
                f"[worker-node-3] kubelet: evicting pods due to memory pressure. "
                f"Node memory={m['memory_usage']:.0f}%. 6 pods evicted."
            )
        return f"No relevant log entries. CPU={m['cpu_usage']:.0f}%"