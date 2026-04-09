"""
SRE RL Environment - Models
Defines Action, Observation, State using OpenEnv-compatible Pydantic dataclasses.
"""

from typing import Optional, List, Dict, Any
from pydantic import Field
from openenv.core.env_server import Action, Observation, State


# ─────────────────────────────────────────────
# Task definitions – the 3 required SRE tasks
# ─────────────────────────────────────────────

TASKS = {
    "pod_crash_loop": {
        "id": "pod_crash_loop",
        "description": (
            "A pod in namespace 'production' is in CrashLoopBackOff. "
            "Pod name: api-server-7d9f. Recent logs show: 'OOMKilled'. "
            "CPU: 12%, Memory: 98%, Latency: 240ms, Error rate: 45%. "
            "Investigate and remediate the issue."
        ),
        "difficulty": "medium",
        "initial_state": {
            "cpu_usage": 12.0,
            "memory_usage": 98.0,
            "latency_ms": 240.0,
            "error_rate": 45.0,
            "pod_status": "CrashLoopBackOff",
            "replica_count": 3,
            "hpa_enabled": False,
        },
        "target_state": {
            "memory_usage_max": 80.0,
            "error_rate_max": 5.0,
            "pod_status": "Running",
        },
        "max_steps": 10,
    },
    "high_latency": {
        "id": "high_latency",
        "description": (
            "Service 'checkout-service' is experiencing high latency. "
            "P99 latency: 4200ms (SLO: 500ms). CPU: 88%, Memory: 62%. "
            "Replica count: 2. Error rate: 8%. HPA is enabled but not scaling. "
            "Diagnose and fix the performance degradation."
        ),
        "difficulty": "hard",
        "initial_state": {
            "cpu_usage": 88.0,
            "memory_usage": 62.0,
            "latency_ms": 4200.0,
            "error_rate": 8.0,
            "pod_status": "Running",
            "replica_count": 2,
            "hpa_enabled": True,
        },
        "target_state": {
            "latency_ms_max": 500.0,
            "cpu_usage_max": 70.0,
            "error_rate_max": 2.0,
        },
        "max_steps": 12,
    },
    "node_out_of_memory": {
        "id": "node_out_of_memory",
        "description": (
            "Node 'worker-node-3' has triggered OOMKilled events. "
            "Node memory: 97%, 6 pods evicted in last 10 minutes. "
            "Service 'data-pipeline' pods keep getting evicted. "
            "CPU: 45%, Latency: 180ms, Error rate: 30%. "
            "Restore cluster stability and prevent further evictions."
        ),
        "difficulty": "hard",
        "initial_state": {
            "cpu_usage": 45.0,
            "memory_usage": 97.0,
            "latency_ms": 180.0,
            "error_rate": 30.0,
            "pod_status": "Evicted",
            "replica_count": 0,
            "hpa_enabled": False,
        },
        "target_state": {
            "memory_usage_max": 75.0,
            "error_rate_max": 5.0,
            "pod_status": "Running",
            "replica_count_min": 2,
        },
        "max_steps": 10,
    },
}

# ─────────────────────────────────────────────
# Valid SRE actions the agent can take
# ─────────────────────────────────────────────

VALID_ACTIONS = [
    "increase_memory_limit",    # Bump memory request/limit for the pod
    "increase_cpu_limit",       # Bump CPU request/limit for the pod
    "scale_replicas_up",        # Add more pod replicas
    "scale_replicas_down",      # Remove pod replicas
    "restart_pod",              # Delete pod (k8s restarts it)
    "enable_hpa",               # Enable Horizontal Pod Autoscaler
    "disable_hpa",              # Disable HPA
    "drain_node",               # kubectl cordon + drain the node
    "analyze_logs",             # Fetch and inspect pod logs (info only, no state change)
    "check_metrics",            # Query metrics (info only, no state change)
    "rollback_deployment",      # Rollback to previous stable deployment
    "apply_resource_quota",     # Apply resource quota to namespace
    "add_node",                 # Provision an additional node to the cluster
    "evict_low_priority_pods",  # Evict best-effort pods to free memory
    "no_op",                    # Take no action this step
]


class SREAction(Action):
    """Action taken by the SRE agent."""
    action_type: str = "analyze_logs"          # One of VALID_ACTIONS
    parameters: Dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""                  # Agent's chain-of-thought (used for LLM judge)


class SREObservation(Observation):
    """Observation returned after each step."""
    # Core cluster metrics
    cpu_usage: float = 0.0              # % 0-100
    memory_usage: float = 0.0          # % 0-100
    latency_ms: float = 0.0            # milliseconds
    error_rate: float = 0.0            # % 0-100

    # Cluster state
    pod_status: str = "Unknown"
    replica_count: int = 0
    hpa_enabled: bool = False

    # Step feedback
    action_effect: str = ""             # Human-readable description of what changed
    reward: float = 0.0
    done: bool = False
    success: bool = False

    # Rich feedback for LLM agent
    feedback: str = ""
    alerts: List[str] = Field(default_factory=list)
    logs_snippet: str = ""              # Simulated kubectl logs output


class SREState(State):
    """Episode-level metadata."""
    task_id: str = ""
    task_description: str = ""
    difficulty: str = "medium"
    step_count: int = 0
    max_steps: int = 10
    cumulative_reward: float = 0.0
    actions_taken: List[str] = Field(default_factory=list)
    resolved: bool = False
    episode_id: Optional[str] = None
