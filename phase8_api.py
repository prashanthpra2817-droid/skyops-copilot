# ============ PHASE 8: HUMAN APPROVAL + FASTAPI ============
# Run AFTER the Phase 7 cell.
import uuid
import time
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

import threading
import urllib.request
import urllib.error
import uvicorn

if "team" not in globals():
    raise RuntimeError("Load skyops_core.py first (python run_demo.py).")


# ---------- 1. HUMAN-IN-THE-LOOP: pause before takeoff ----------
def execute_with_approval(s):
    p = s["proposal"] or {}
    approved = (s["safety"] or {}).get("approved")
    if not approved or not p.get("drone_id"):
        result = {"created": False,
                  "problems": ["not approved by safety"]}
        return {"mission": result,
                "log": say("executor", "supervisor", result)}

    # The graph STOPS here and waits for a human answer.
    # Nothing is created before the human says yes.
    answer = interrupt({"question": "Approve this takeoff?",
                        "proposal": p,
                        "safety_review": s["safety"]})

    if answer.get("approved"):
        result = create_mission_logged(p["drone_id"], p["site"],
                                       p["task_type"])
        result["approved_by"] = answer.get("operator", "unknown")
    else:
        why = answer.get("reason", "no reason given")
        result = {"created": False,
                  "problems": ["operator rejected: " + why]}
    return {"mission": result,
            "log": say("executor", "supervisor", result)}


hb = StateGraph(TeamState)
hb.add_node("supervisor", supervisor_node)
hb.add_node("planner", planner_node)
hb.add_node("safety", safety_node)
hb.add_node("execute", execute_with_approval)   # <-- new version
hb.add_node("vision", vision_node)
hb.add_node("report", report_node)
hb.add_edge(START, "supervisor")
hb.add_conditional_edges(
    "supervisor",
    lambda s: s["next"],
    {"planner": "planner", "safety": "safety", "execute": "execute",
     "vision": "vision", "finish": "report"})
for worker in ["planner", "safety", "execute", "vision"]:
    hb.add_edge(worker, "supervisor")
hb.add_edge("report", END)
# A checkpointer is REQUIRED for pause/resume: it saves the state
approval_team = hb.compile(checkpointer=InMemorySaver())


def start_job(goal):
    """Run the team until it finishes OR pauses for approval."""
    reset_world()
    job_id = "job-" + uuid.uuid4().hex[:6]
    config = {"configurable": {"thread_id": job_id}}
    start = {"goal": goal, "log": [], "proposal": None,
             "safety": None, "vision": None, "mission": None,
             "next": "", "instruction": "", "rounds": 0}
    out = approval_team.invoke(start, config)
    return job_id, job_status(job_id, out)


def resume_job(job_id, approved, operator, reason=""):
    """Give the human answer and let the team continue."""
    config = {"configurable": {"thread_id": job_id}}
    answer = {"approved": approved, "operator": operator,
              "reason": reason}
    out = approval_team.invoke(Command(resume=answer), config)
    return job_status(job_id, out)


def job_status(job_id, out):
    if "__interrupt__" in out:
        question = out["__interrupt__"][0].value
        return {"job_id": job_id, "status": "waiting_for_approval",
                "approval_request": question}
    report = out["log"][-1]["content"] if out.get("log") else ""
    return {"job_id": job_id, "status": "done",
            "mission": out.get("mission"), "report": report}


# ---------- 2. FASTAPI: the same team as a web API ----------
app = FastAPI(title="SkyOps Copilot API")
JOBS = {}                                  # job_id -> last status


class JobRequest(BaseModel):
    goal: str


class ApprovalRequest(BaseModel):
    approved: bool
    operator: str
    reason: str = ""


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}


@app.post("/missions")
def create_job(req: JobRequest):
    if len(req.goal.strip()) < 5:
        raise HTTPException(400, "Goal is too short")
    job_id, status = start_job(req.goal)
    JOBS[job_id] = status
    return status


@app.post("/missions/{job_id}/approval")
def approve_job(job_id: str, req: ApprovalRequest):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job id")
    if JOBS[job_id]["status"] != "waiting_for_approval":
        raise HTTPException(409, "This job is not waiting for approval")
    status = resume_job(job_id, req.approved, req.operator, req.reason)
    JOBS[job_id] = status
    return status


@app.get("/missions/history")
def history(limit: int = 5):
    return get_mission_history(limit=limit)


# ---------- 3. RUN A REAL SERVER + CALL IT LIKE AN APP WOULD ----------
PORT = 8008
BASE = "http://127.0.0.1:" + str(PORT)

if globals().get("_api_server") is None:
    _cfg = uvicorn.Config(app, host="127.0.0.1", port=PORT,
                          log_level="warning")
    _api_server = uvicorn.Server(_cfg)
    threading.Thread(target=_api_server.run, daemon=True).start()
    for _ in range(50):                     # wait up to 10 seconds
        if _api_server.started:
            break
        time.sleep(0.2)
else:
    # server already running from an earlier run: use the new app code
    _api_server.config.app = app
    _api_server.config.loaded_app = app
print("🌐 API running at", BASE, "(docs page:", BASE + "/docs)")


def call_api(method, path, body=None):
    """Send an HTTP request with Python's built-in urllib."""
    data = None
    if body is not None:
        data = json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            code, raw = resp.status, resp.read()
    except urllib.error.HTTPError as err:
        code, raw = err.code, err.read()
    try:
        return code, json.loads(raw)
    except ValueError:
        return code, {"raw_text": raw.decode(errors="replace")[:500]}


code, health_info = call_api("GET", "/health")
print("GET /health ->", code, health_info)

goal = "Create an inspection mission at Site A with a safe drone."
code, job = call_api("POST", "/missions", {"goal": goal})
print("")
print("POST /missions ->", code)
print(json.dumps(job, indent=1)[:900])

if job.get("status") == "waiting_for_approval":
    print("")
    print("⏸️  The team is PAUSED. No drone has taken off yet.")
    print("📋 Missions so far:", MISSIONS or "none")

    # The operator clicks APPROVE (set approved to False to reject)
    answer = {"approved": True, "operator": "Prashanth"}
    answer["reason"] = "checked on camera"
    url = "/missions/" + job["job_id"] + "/approval"
    code2, done = call_api("POST", url, answer)
    print("")
    print("POST", url, "->", code2)
    print(json.dumps(done, indent=1)[:900])

print("")
code3, hist = call_api("GET", "/missions/history")
print("GET /missions/history ->", code3)
print(json.dumps(hist, indent=1)[:600])

# Bad inputs get clear errors (no LLM calls):
print("")
print("Short goal ->", call_api("POST", "/missions", {"goal": "hi"}))
fake = {"approved": True, "operator": "x"}
print("Unknown job ->", call_api("POST", "/missions/job-xyz/approval", fake))
