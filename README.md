# SRE Kubernetes RL Environment 🚨

A **simulated Site Reliability Engineering (SRE) environment** built on [Meta's OpenEnv framework](https://github.com/meta-pytorch/OpenEnv) for the **Meta × Scaler PyTorch OpenEnv Hackathon 2026**.

An LLM agent acts as an on-call SRE, diagnosing and remediating Kubernetes cluster incidents — **no real cluster required**. All state transitions are analytically simulated with Gaussian noise to model live cluster dynamics.

---

## Tasks

| Task ID | Difficulty | Incident |
|---|---|---|
| `pod_crash_loop` | Medium | `api-server-7d9f` in CrashLoopBackOff due to OOMKill (memory 98%) |
| `high_latency` | Hard | `checkout-service` P99 latency at 4200ms vs 500ms SLO, CPU 88% |
| `node_out_of_memory` | Hard | `worker-node-3` OOM with 6 pod evictions, memory 97% |

---

## File Structure

```
sre-env/
├── models.py           # SREAction, SREObservation, SREState (OpenEnv Pydantic models)
├── client.py           # SREEnv client (HTTPEnvClient subclass)
├── inference.py        # LLM agent iterating all 3 tasks with required stdout format
├── server/
│   ├── __init__.py
│   ├── environment.py  # Core simulation engine + reward logic
│   └── app.py          # FastAPI server (reset, step, state + extras)
├── Dockerfile          # OpenEnv-compatible container
├── openenv.yaml        # Environment metadata
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quick Start (Local)

```bash
# 1. Clone and install
git clone <your-repo-url>
cd sre-env
pip install -r requirements.txt
git clone https://github.com/meta-pytorch/OpenEnv.git
export PYTHONPATH=$PYTHONPATH:OpenEnv/src:.

# 2. Start the server
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload

# 3. Smoke test the client
python client.py

# 4. Run the LLM agent
export OPENAI_API_KEY=sk-...
python inference.py

# Or with HuggingFace Qwen:
export HF_TOKEN=hf_...
python inference.py
```

---

## Docker

```bash
docker build -t sre-k8s-env:latest .
docker run -p 7860:7860 -e OPENAI_API_KEY=$OPENAI_API_KEY sre-k8s-env:latest
curl http://localhost:7860/health
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/reset` | Start a new episode (`{"task_id": "pod_crash_loop"}`) |
| `POST` | `/step` | Take an action (`{"action_type": "...", "reasoning": "..."}`) |
| `GET` | `/state` | Get current episode metadata |
| `GET` | `/tasks` | List all tasks and valid actions |
| `GET` | `/grader` | Normalized score 0.0–1.0 for current episode |
| `GET` | `/baseline` | Oracle baseline results for all 3 tasks |
| `GET` | `/health` | Health check |

---

## Reward Design

| Event | Reward |
|---|---|
| Task fully resolved | +1.00 + efficiency bonus (up to +0.50) |
| Metric meaningfully improved | +0.15 to +0.30 |
| Metric worsened | -0.20 |
| Invalid / irrelevant action | -0.10 to -0.30 |
| Info action (logs/metrics) | +0.02 |
| Per-step penalty | -0.05 |
| Timeout (max steps reached) | -0.50 |

---

## Stdout Format (Required by OpenEnv)

```
[START] task=pod_crash_loop env=sre-k8s-env model=gpt-4o-mini
[STEP] step=1 action={"action_type": "analyze_logs"} reward=0.02 done=false error=None
[STEP] step=2 action={"action_type": "increase_memory_limit"} reward=0.25 done=false error=None
[STEP] step=3 action={"action_type": "restart_pod"} reward=1.10 done=true error=None
[END] success=true steps=3 score=0.921 rewards=0.02,0.25,1.10
```

---

## Deployment to Hugging Face Spaces

```bash
pip install openenv-core
openenv validate          # check structure
openenv push              # publish to HF Spaces (requires HF_TOKEN)
```

Or manually: create a HF Space (Docker SDK), push this repo to its root, set `OPENAI_API_KEY` or `HF_TOKEN` as a Space secret.
