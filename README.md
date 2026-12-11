# SkyOps Copilot 🚁

**A multi-agent AI assistant for drone operations.**
An operator types a goal like *"Inspect the solar panels at Site A"*, and a team of AI agents plans the mission, checks it against live data and company safety rules, waits for a human to approve the takeoff, analyses the drone images, and writes a report.

> **Note:** this is a learning prototype. The drone fleet, weather, airspace data and drone images are **simulated**. The agent logic, RAG, memory, vision analysis, human approval and API are real and run against a real LLM (Google Gemini).

---

## Architecture

```mermaid
graph TD
    START([Operator goal]) --> SUP{Supervisor agent}
    SUP -->|1| PLAN[Planner agent<br/>picks the best drone]
    SUP -->|2| SAFE[Safety agent<br/>live data + SOP search]
    SUP -->|3| EXEC[Executor - plain code<br/>only if safety approved]
    SUP -->|4| VIS[Vision agent<br/>analyses drone images]
    PLAN --> SUP
    SAFE --> SUP
    EXEC --> SUP
    VIS --> SUP
    EXEC -.->|pause| HUMAN([Human approves takeoff])
    HUMAN -.->|resume| EXEC
    SUP -->|finish| REP[Report] --> END([Final report])
```

| Agent | Job | Tools it may use |
|---|---|---|
| **Supervisor** | Decides which agent works next | none (routing only) |
| **Planner** | Picks the best drone | fleet status, drone details, sites, mission history |
| **Safety** | Approves or rejects the plan | weather, airspace, drone details, SOP search (RAG) |
| **Vision** | Finds cracks, hot spots, intruders in images | list images, analyse image (VLM) |
| **Executor** | Creates the mission | plain Python, runs only after safety **and** human approval |

## Features

- **Multi-agent orchestration (LangGraph):** supervisor pattern with shared state and a log of every agent-to-agent message.
- **Tool calling:** agents call Python functions (fleet, weather, airspace, missions) through JSON tool schemas.
- **Agentic RAG:** company SOP documents are chunked, embedded (MiniLM) and stored in ChromaDB. Agents search them as a tool and cite the source file.
- **Vision (VLM):** drone images are sent to Gemini and returned as a validated JSON report (findings, severity, confidence).
- **Memory:** short-term (LangGraph checkpointer per conversation) and long-term (SQLite mission log and operator notes).
- **Human-in-the-loop:** the graph pauses with `interrupt()` before takeoff and resumes after the operator approves or rejects.
- **FastAPI service:** `/health`, `POST /missions`, `POST /missions/{job_id}/approval`, `GET /missions/history`.
- **Reliability:** Pydantic validation with retry, throttling and backoff for rate limits, step and round limits, fail-safe defaults, LangSmith tracing (optional).

## Safety design

1. **Separation of duties:** the agent that plans cannot approve, and neither can execute.
2. **Least privilege:** each agent can only use its own tools. Other tool calls are blocked.
3. **Policy as code:** critical limits (minimum battery, maximum wind per mission type) are checked in Python inside the action tool, so they never depend on the LLM or on retrieval being perfect.
4. **Fail-safe defaults:** an unclear safety answer counts as rejected. A bad supervisor answer falls back to a fixed safe order.
5. **Human approval:** nothing is created until a human says yes.
6. **Human review for vision:** high-severity or low-confidence findings are always flagged for a human, in code.

## Project structure

```
skyops-copilot/
├── skyops_core.py     # all building blocks: LLM client, tools, RAG, memory, vision, multi-agent team
├── phase8_api.py      # human approval + FastAPI service + demo calls
├── run_demo.py        # runs everything from the command line
├── requirements.txt
├── .env.example       # copy to .env and add your key
└── docs/notes.html    # handwritten-style study notes for every phase
```

## Setup

```bash
git clone https://github.com/prashanthpra2817-droid/skyops-copilot.git
cd skyops-copilot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your Gemini API key in .env
```

Get a free Gemini API key at [aistudio.google.com](https://aistudio.google.com).

## Run

**Command line:**

```bash
python run_demo.py
```

**Jupyter notebook** (in this folder):

```python
%run -i skyops_core.py
%run -i phase8_api.py
```

While the demo runs, the API docs page is available at `http://127.0.0.1:8008/docs`.

## Sample output (real run)

```
🧭 SUPERVISOR round 1 → planner: Select the best drone for the inspection mission at Site A.
      🔧 planner -> get_fleet_status {"site":"Site A"}
   📨 planner → supervisor: {'drone_id': 'D1', 'site': 'Site A', 'task_type': 'inspection',
      'reason': 'D1 is idle at Site A with the highest battery (92%) ...'}

🧭 SUPERVISOR round 2 → safety: Review the proposed drone D1 ...
      🔧 safety -> get_weather {"site":"Site A"}
      🔧 safety -> check_no_fly_zone {"site":"Site A"}
      🔧 safety -> search_sop {"query":"battery for inspection"}
      🔧 safety -> search_sop {"query":"wind weather inspection"}
      🔧 safety -> search_sop {"query":"Site A rules"}
      🔧 safety -> search_sop {"query":"D1 incident reports"}
   📨 safety → supervisor: {'approved': True, 'reasons': ['92% battery exceeds the 60% minimum ...']}

🧭 SUPERVISOR round 3 → execute: Create the mission for drone D1 at Site A ...
POST /missions -> 200   "status": "waiting_for_approval"
```

Vision example: on a test image of a solar farm, the VLM reported a **crack (row 2, panel 4, high severity)** and a **hot spot (row 3, panel 3, medium)**, and found **no defects** on a clean image.

## What I learned (problems I hit and fixed)

| Problem | Fix |
|---|---|
| Gemini rejected the second tool call (400) | Send the model's message back unchanged, so its hidden *thought signature* is kept |
| Free-tier rate limits (429) and daily quota | Throttling, exponential backoff, retry only on temporary errors, switch to a lighter model |
| Agent created an unsafe survey mission | Its search mixed 4 topics, so the wind rule was not retrieved. Fixed with focused searches, policy-as-code limits and an eval test |
| A test passed while the agent did nothing | Added a "nudge" node and tests that check behaviour (which tools were called), not only the result |
| New `openai` version put `Omit` placeholders in messages | Clean messages before reuse (`safe_dump`), and pin versions |

## Limitations and next steps

- Fleet, weather, airspace and images are simulated. Next step: connect real drone and weather APIs.
- In-memory checkpointer. For production: Postgres checkpointer, background workers, Docker, cloud deployment, authentication for approvals.
- Vision is checked on a few synthetic images. Next step: a labelled test set to measure accuracy.

## Tech stack

Python · LangGraph · Google Gemini (OpenAI-compatible API) · ChromaDB · Pydantic · SQLite · FastAPI · Uvicorn · LangSmith

---

Built by **Korra Prashanth Nayak** as a hands-on project to learn agentic AI.
