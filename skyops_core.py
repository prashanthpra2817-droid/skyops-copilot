# =====================================================================
# SkyOps Copilot - ALL building blocks in one file (Phases 0-7)
# Usage:
#   Script:    python run_demo.py            (reads LLM_API_KEY from env / .env)
#   Notebook:  %run -i skyops_core.py   then   %run -i phase8_api.py
# This file makes NO agent runs by itself (only 1 tiny "hi" setup check).
# =====================================================================
import os
import sys

# ======================= PHASE 0 + 1 =======================
import json
from typing import Literal, Optional
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

# ---- 1. SETTINGS: the key comes from the environment / .env (never hard-code it) ----
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
API_KEY = str(globals().get("API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
if not API_KEY:
    raise RuntimeError("No API key found. Copy .env.example to .env and set LLM_API_KEY.")
BASE_URL = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
MODEL = globals().get("MODEL") or os.getenv("LLM_MODEL", "models/gemini-flash-lite-latest")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


def chat(messages, **kwargs):
    """Send messages to the LLM, get text back."""
    response = client.chat.completions.create(model=MODEL, messages=messages, **kwargs)
    return response.choices[0].message.content


def safe_dump(msg):
    """Turn the LLM's message into plain JSON-safe data.
    Newer openai versions may put special 'Omit' objects inside the
    message; those cannot be sent back, so we remove them here."""
    d = msg.model_dump(exclude_none=True)
    d = json.loads(json.dumps(d, default=lambda o: None))

    def drop_nulls(x):
        if isinstance(x, dict):
            return {k: drop_nulls(v) for k, v in x.items() if v is not None}
        if isinstance(x, list):
            return [drop_nulls(v) for v in x]
        return x
    return drop_nulls(d)


def chat_with_tools(messages, tools, **kwargs):
    """Send messages + tool menu, get the full message back (may contain tool calls)."""
    response = client.chat.completions.create(model=MODEL, messages=messages, tools=tools, **kwargs)
    return response.choices[0].message


# =============================== PHASE 0 ===============================


class MissionRequest(BaseModel):
    site: str = Field(description="Site name, e.g. 'Site B'")
    task_type: Literal["inspection", "patrol", "survey", "emergency"]
    deadline: Optional[str] = Field(None, description="Deadline as given, e.g. '5 pm'")
    constraints: list[str] = Field(default_factory=list)
    priority: Literal["low", "medium", "high"] = "medium"


PARSER_PROMPT = f"""You convert drone operator requests into JSON.
Return ONLY a JSON object matching this schema, no extra text:
{json.dumps(MissionRequest.model_json_schema(), indent=2)}"""


def clean_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    return text


def parse_request(user_text, max_retries=3):
    messages = [{"role": "system", "content": PARSER_PROMPT},
                {"role": "user", "content": user_text}]
    for attempt in range(1, max_retries + 1):
        raw = chat(messages, temperature=0)
        try:
            return MissionRequest.model_validate(json.loads(clean_json(raw)))
        except (json.JSONDecodeError, ValidationError) as err:
            print(f"Attempt {attempt} failed: {err}")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Your JSON was invalid: {err}. Fix it and return only JSON."})
    raise ValueError("LLM could not produce valid JSON after retries")




# =============================== PHASE 1 ===============================
FLEET = {
    "D1": {"site": "Site A", "battery": 92, "status": "idle"},
    "D2": {"site": "Site B", "battery": 35, "status": "idle"},
    "D3": {"site": "Site B", "battery": 81, "status": "idle"},
    "D4": {"site": "Site B", "battery": 77, "status": "charging"},
}
WEATHER = {
    "Site A": {"wind_kmph": 12, "rain": False},
    "Site B": {"wind_kmph": 18, "rain": False},
    "Site C": {"wind_kmph": 34, "rain": True},
}
NO_FLY_SITES = {"Site C": "Near airport, restricted airspace"}


# Part 1: the real functions
def get_fleet_status(site):
    drones = {d: info for d, info in FLEET.items() if info["site"] == site}
    if not drones:
        return {"error": f"No drones found at '{site}'. Known sites: Site A, Site B, Site C"}
    return {"site": site, "drones": drones}


def get_weather(site):
    if site not in WEATHER:
        return {"error": f"Unknown site '{site}'"}
    return {"site": site, **WEATHER[site]}


def check_no_fly_zone(site):
    if site in NO_FLY_SITES:
        return {"site": site, "allowed": False, "reason": NO_FLY_SITES[site]}
    return {"site": site, "allowed": True}


# Part 2: the tool menu the LLM reads
def site_tool(name, description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": {"site": {"type": "string", "description": "Site name, e.g. 'Site B'"}},
                       "required": ["site"]}}}


TOOLS_SCHEMA = [
    site_tool("get_fleet_status", "Get all drones at a site with battery % and status."),
    site_tool("get_weather", "Get current wind speed (km/h) and rain at a site."),
    site_tool("check_no_fly_zone", "Check if drone flight is legally allowed at a site."),
]

# Part 3: name -> function, and a safe runner
TOOL_REGISTRY = {"get_fleet_status": get_fleet_status,
                 "get_weather": get_weather,
                 "check_no_fly_zone": check_no_fly_zone}


def run_tool(name, arguments_json):
    if name not in TOOL_REGISTRY:
        return json.dumps({"error": f"Unknown tool '{name}'"})
    try:
        result = TOOL_REGISTRY[name](**json.loads(arguments_json or "{}"))
    except Exception as err:
        result = {"error": f"{type(err).__name__}: {err}"}
    return json.dumps(result)


def ask_with_tools(question):
    messages = [
        {"role": "system", "content": """You are a drone operations assistant.
Use the tools to get real data. Never guess battery, weather or airspace.
A drone is ready only if: status is idle, battery >= 40%, wind < 25 km/h, no rain, flight allowed."""},
        {"role": "user", "content": question},
    ]
    msg = chat_with_tools(messages, TOOLS_SCHEMA, temperature=0)          # Round 1
    if not msg.tool_calls:
        return msg.content
    messages.append({"role": "assistant", "content": msg.content or "",
                     "tool_calls": [{"id": tc.id, "type": "function",
                                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                    for tc in msg.tool_calls]})
    for tc in msg.tool_calls:                                             # our code runs the tools
        result = run_tool(tc.function.name, tc.function.arguments)
        print(f"🔧 {tc.function.name}({tc.function.arguments}) -> {result}")
        messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
    return chat_with_tools(messages, TOOLS_SCHEMA, temperature=0).content  # Round 2



# ======================= PHASE 2 =======================
# ================== PHASE 2: The Agent Loop (ReAct) ==================
# Run the Phase 0 + 1 cell FIRST. This cell re-uses its client, tools and run_tool().
import copy, time
from openai import RateLimitError, APIConnectionError, InternalServerError


# ---------- 1. Reset the fake world (so every run starts fresh) ----------
INITIAL_FLEET = {
    "D1": {"site": "Site A", "battery": 92, "status": "idle"},
    "D2": {"site": "Site B", "battery": 35, "status": "idle"},
    "D3": {"site": "Site B", "battery": 81, "status": "idle"},
    "D4": {"site": "Site B", "battery": 77, "status": "charging"},
    "D5": {"site": "Site C", "battery": 95, "status": "idle"},
}
MISSIONS = {}


def reset_world():
    FLEET.clear()
    FLEET.update(copy.deepcopy(INITIAL_FLEET))
    MISSIONS.clear()


# ---------- 2. New tools ----------
def list_sites():
    return {"sites": sorted(WEATHER.keys())}


def get_drone_details(drone_id):
    if drone_id not in FLEET:
        return {"error": f"No drone '{drone_id}'. Known drones: {list(FLEET)}"}
    return {"drone_id": drone_id, **FLEET[drone_id]}


def create_mission(drone_id, site, task_type):
    """ACTION tool: it changes the world. So it checks every safety rule IN CODE,
    even if the LLM already 'decided' it is safe. This is a guardrail."""
    d = FLEET.get(drone_id)
    if d is None:
        return {"created": False, "problems": [f"No drone '{drone_id}'"]}
    problems = []
    if d["site"] != site:
        problems.append(f"{drone_id} is at {d['site']}, not {site}")
    if d["status"] != "idle":
        problems.append(f"{drone_id} status is '{d['status']}', must be 'idle'")
    if d["battery"] < 40:
        problems.append(f"{drone_id} battery {d['battery']}% is below 40%")
    w = WEATHER.get(site)
    if w is None:
        problems.append(f"Unknown site '{site}'")
    else:
        if w["wind_kmph"] >= 25:
            problems.append(f"Wind {w['wind_kmph']} km/h is too high (limit 25)")
        if w["rain"]:
            problems.append("It is raining")
    if site in NO_FLY_SITES:
        problems.append(f"No-fly zone: {NO_FLY_SITES[site]}")
    if problems:
        return {"created": False, "problems": problems}

    mission_id = f"M{len(MISSIONS) + 1:03d}"
    MISSIONS[mission_id] = {"drone_id": drone_id, "site": site, "task_type": task_type}
    d["status"] = "on_mission"
    return {"created": True, "mission_id": mission_id, **MISSIONS[mission_id]}


def make_tool(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


AGENT_TOOLS = TOOLS_SCHEMA + [
    make_tool("list_sites", "List all site names.", {}, []),
    make_tool("get_drone_details", "Get one drone's site, battery % and status.",
              {"drone_id": {"type": "string", "description": "e.g. 'D3'"}}, ["drone_id"]),
    make_tool("create_mission",
              "Create a drone mission. Only call this after checking fleet, weather and airspace.",
              {"drone_id": {"type": "string"},
               "site": {"type": "string"},
               "task_type": {"type": "string", "enum": ["inspection", "patrol", "survey", "emergency"]}},
              ["drone_id", "site", "task_type"]),
]
TOOL_REGISTRY.update({"list_sites": list_sites,
                      "get_drone_details": get_drone_details,
                      "create_mission": create_mission})


# ---------- 3. Safe LLM call: retry only on temporary errors ----------
def call_llm(messages, tools, retries=3):
    for attempt in range(retries):
        try:
            return chat_with_tools(messages, tools, temperature=0)
        except (RateLimitError, APIConnectionError, InternalServerError) as e:
            wait = 2 ** attempt * 5
            print(f"⚠️ {type(e).__name__}, waiting {wait}s and retrying...")
            time.sleep(wait)
    raise RuntimeError("LLM still failing after retries")


# ---------- 4. THE AGENT LOOP ----------
AGENT_PROMPT = """You are SkyOps, an autonomous drone operations agent.
Work step by step:
1. First write a short plan (1-3 lines).
2. Use tools to collect facts. Never guess.
3. After each tool result, decide the next step.
4. When the goal is done (or impossible), give a short final answer with reasons.
Rules: a drone can fly only if idle, battery >= 40%, wind < 25 km/h, no rain, and the site is not a no-fly zone."""

MAX_STEPS = 8


def run_agent(goal):
    print(f"\n🎯 GOAL: {goal}")
    messages = [{"role": "system", "content": AGENT_PROMPT},
                {"role": "user", "content": goal}]

    for step in range(1, MAX_STEPS + 1):
        msg = call_llm(messages, AGENT_TOOLS)                      # THINK
        messages.append(safe_dump(msg))         # keep it exactly

        if msg.content:
            print(f"\n💭 Step {step} thought: {msg.content.strip()}")

        if not msg.tool_calls:                                     # no more actions -> done
            return msg.content

        for tc in msg.tool_calls:                                  # ACT
            result = run_tool(tc.function.name, tc.function.arguments)
            print(f"🔧 Step {step} action: {tc.function.name}({tc.function.arguments})")
            print(f"   👀 observation: {result}")                  # OBSERVE
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return f"⛔ Stopped after {MAX_STEPS} steps without finishing (safety limit)."



# ======================= PHASE 3 =======================
# ================== PHASE 3: The same agent, built with LangGraph ==================
# Run the Phase 0+1 cell and the Phase 2 cell FIRST (this re-uses their tools).
import os, json, operator

from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END


# ---------- 0. (Optional) LangSmith tracing ----------
# Free account at smith.langchain.com -> Settings -> API Keys. Leave "" to skip.
LANGSMITH_API_KEY = globals().get("LANGSMITH_API_KEY") or os.getenv("LANGSMITH_API_KEY", "")
if LANGSMITH_API_KEY:
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = LANGSMITH_API_KEY
    os.environ["LANGSMITH_PROJECT"] = "skyops-copilot"
    from langsmith.wrappers import wrap_openai
    if not getattr(client, "_skyops_traced", False):
        client = wrap_openai(client)          # every LLM call now shows up in LangSmith
        client._skyops_traced = True
    print("📡 LangSmith tracing ON -> open smith.langchain.com, project 'skyops-copilot'")
else:
    print("ℹ️ LangSmith tracing OFF (add a key above to turn it on)")


# ---------- 1. STATE: the shared notebook every node reads and writes ----------
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]   # operator.add = new messages are APPENDED
    steps: int                                # how many times the agent node ran


# ---------- 2. NODES: plain Python functions (state in -> changes out) ----------
def agent_node(state: AgentState) -> dict:
    """THINK: ask the LLM what to do next."""
    msg = call_llm(state["messages"], AGENT_TOOLS)
    return {"messages": [safe_dump(msg)], "steps": state["steps"] + 1}


def tools_node(state: AgentState) -> dict:
    """ACT + OBSERVE: run every tool the LLM asked for."""
    last = state["messages"][-1]
    results = []
    for tc in last["tool_calls"]:
        name, args = tc["function"]["name"], tc["function"]["arguments"]
        output = run_tool(name, args)
        results.append({"role": "tool", "tool_call_id": tc["id"], "content": output})
    return {"messages": results}


# ---------- 3. EDGES: who runs next? ----------
def route_after_agent(state: AgentState) -> str:
    last = state["messages"][-1]
    if not last.get("tool_calls"):
        return "done"                         # LLM gave a final answer
    if state["steps"] >= MAX_STEPS:
        return "done"                         # safety limit
    return "use_tools"


builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent, {"use_tools": "tools", "done": END})
builder.add_edge("tools", "agent")            # after tools, always go back to think
graph = builder.compile()



# ---------- 4. RUN: stream each step so we can watch the graph work ----------
def run_graph(goal):
    print(f"\n🎯 GOAL: {goal}")
    start = {"messages": [{"role": "system", "content": AGENT_PROMPT},
                          {"role": "user", "content": goal}],
             "steps": 0}
    final_state = None
    for update in graph.stream(start, stream_mode="updates"):
        for node_name, change in update.items():
            for m in change.get("messages", []):
                if node_name == "agent":
                    if m.get("content"):
                        print(f"💭 [agent] {m['content'].strip()[:300]}")
                    for tc in m.get("tool_calls", []):
                        print(f"   ➡️ wants {tc['function']['name']}({tc['function']['arguments']})")
                else:
                    print(f"🔧 [tools] {m['content'][:200]}")
    return MISSIONS



# ======================= PATIENT call_llm (rate-limit fix) =======================
import time
from openai import RateLimitError, APIConnectionError, InternalServerError

MIN_GAP_SECONDS = float(os.getenv("LLM_MIN_GAP_SECONDS", "4"))   # pause between LLM calls (free tier)
_last_call = [0.0]


def call_llm(messages, tools, retries=4):
    for attempt in range(retries):
        gap = time.time() - _last_call[0]
        if gap < MIN_GAP_SECONDS:
            time.sleep(MIN_GAP_SECONDS - gap)
        try:
            _last_call[0] = time.time()
            return chat_with_tools(messages, tools, temperature=0)
        except (RateLimitError, APIConnectionError, InternalServerError) as e:
            wait = min(60, 15 * (attempt + 1))
            reason = str(getattr(e, "body", "") or e)[:150]
            print(f"⚠️ {type(e).__name__} (try {attempt + 1}/{retries}), waiting {wait}s... {reason}")
            time.sleep(wait)
    raise RuntimeError("LLM still failing after retries")


# ======================= PHASE 4: RAG =======================
# ================== PHASE 4: RAG - let the agent read company SOP documents ==================
# Run Phase 0+1, Phase 2, Phase 3 cells FIRST (and the "patient call_llm" fix cell if you used it).
import json
import chromadb


# ---------- 1. The company documents (in real life: PDFs, wiki pages, manuals) ----------
DOCUMENTS = {
    "battery_policy.md": """
# Battery Policy
## Minimum battery at takeoff
Inspection missions need at least 60% battery. Patrol missions need at least 50%.
Survey missions fly long routes and need at least 70%. Emergency missions may take off with 30%.
## Return to dock
Any drone that falls below 20% during a mission must return to dock immediately.
""",
    "weather_policy.md": """
# Weather Policy
## Wind limits
General flights are allowed only when wind is below 25 km/h.
Survey missions need wind below 15 km/h, because strong wind makes mapping images blurry.
## Rain
No drone may fly in rain. Our drones are not waterproof.
""",
    "site_rules.md": """
# Site Rules
## Site A - Solar farm
Thermal inspections at Site A must be done between 10:00 and 14:00 for accurate panel temperature readings.
## Site B - Electrical substation
Drones must stay at least 30 metres away from transformers at Site B to avoid magnetic interference.
## Site C - Near airport
Site C is inside airport controlled airspace. No flight is allowed without an ATC clearance code,
even for emergencies. Emergency flights also need supervisor approval.
""",
    "incident_reports.md": """
# Incident Reports
## 2026-10-03 - Drone D2
D2 lost power suddenly at 38% battery. Battery health is degraded. Do not use D2 for long missions until the battery is replaced.
## 2026-11-12 - Drone D4
D4 had a GPS drift near the Site B transformers. Keep extra distance from transformers.
""",
}


# ---------- 2. CHUNKING: cut documents into small pieces (one per "##" section) ----------
def chunk_document(source, text):
    chunks, title, current = [], "", []
    for line in text.strip().splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if current:
                chunks.append(" ".join(current))
            current = [f"{title} - {line[3:].strip()}:"]
        elif line.strip():
            current.append(line.strip())
    if current:
        chunks.append(" ".join(current))
    return [{"id": f"{source}#{i}", "text": c, "source": source} for i, c in enumerate(chunks)]


ALL_CHUNKS = [c for src, txt in DOCUMENTS.items() for c in chunk_document(src, txt)]
print(f"📄 {len(DOCUMENTS)} documents -> {len(ALL_CHUNKS)} chunks")


# ---------- 3. EMBEDDINGS: turn text into numbers (vectors) that capture meaning ----------
try:
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    _semantic = DefaultEmbeddingFunction()          # small local model (all-MiniLM-L6-v2), free
    _semantic(["test"])                             # first run downloads ~80 MB
    def embed(texts):
        return [list(map(float, v)) for v in _semantic(texts)]
    print("🧠 Using semantic embeddings (MiniLM)")
except Exception as e:
    from sklearn.feature_extraction.text import HashingVectorizer
    _hv = HashingVectorizer(n_features=512, stop_words="english", alternate_sign=False, norm="l2")
    def embed(texts):
        return _hv.transform(texts).toarray().tolist()
    print(f"⚠️ Semantic model not available ({type(e).__name__}); using keyword embeddings instead")


# ---------- 4. VECTOR DATABASE: store chunks + vectors in Chroma ----------
chroma = chromadb.Client()                          # in-memory; use PersistentClient(path=...) to save to disk
try:
    chroma.delete_collection("skyops_sop")          # start clean if you re-run this cell
except Exception:
    pass
sop_db = chroma.create_collection("skyops_sop", metadata={"hnsw:space": "cosine"})
sop_db.add(ids=[c["id"] for c in ALL_CHUNKS],
           documents=[c["text"] for c in ALL_CHUNKS],
           metadatas=[{"source": c["source"]} for c in ALL_CHUNKS],
           embeddings=embed([c["text"] for c in ALL_CHUNKS]))


# ---------- 5. RETRIEVAL: find the chunks closest in meaning to a question ----------
def search_sop(query, k=3):
    res = sop_db.query(query_embeddings=embed([query]), n_results=k)
    return {"query": query, "results": [
        {"source": meta["source"], "text": doc, "score": round(1 - dist, 3)}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]}


print("\n🔎 Retrieval test (no LLM used, costs no quota):")
for q in ["What battery does a survey need?", "Can we fly near the airport in an emergency?"]:
    top = search_sop(q, k=1)["results"][0]
    print(f"  Q: {q}\n  -> [{top['source']}] (score {top['score']}) {top['text'][:110]}...")


# ---------- 6. Give the agent a new tool: search_sop ----------
AGENT_TOOLS = [t for t in AGENT_TOOLS if t["function"]["name"] != "search_sop"] + [
    make_tool("search_sop",
              "Search company SOP documents (battery, weather, site rules, incident reports). "
              "Use it before creating any mission.",
              {"query": {"type": "string", "description": "What rule you need, e.g. 'battery for survey'"}},
              ["query"]),
]
TOOL_REGISTRY["search_sop"] = search_sop

AGENT_PROMPT = """You are SkyOps, an autonomous drone operations agent.
Work step by step:
1. Write a short plan (1-3 lines).
2. Get live facts with tools (fleet, weather, airspace). Never guess.
3. BEFORE creating a mission, use search_sop to find the rules for this mission type, this site,
   and any incident reports about the chosen drone. Company SOP rules are stricter than general rules.
4. Only create a mission if it follows ALL rules. Otherwise explain why not.
5. Final answer: short, with reasons, and cite the SOP source file names you used.
Basic rules: drone idle, battery >= 40%, wind < 25 km/h, no rain, not a no-fly zone."""



RAG_GOALS = [
    "Create a survey mission at Site B with the best available drone.",
    "Create an inspection mission at Site A. Tell me any special site rules.",
]

# ======================= FIX 1: focused search + policy as code =======================
TOOL_REGISTRY["search_sop"] = lambda query, k=4: search_sop(query, k)

AGENT_PROMPT = """You are SkyOps, an autonomous drone operations agent.
Work step by step:
1. Write a short plan (1-3 lines).
2. Get live facts with tools (fleet, weather, airspace). Never guess.
3. BEFORE creating a mission, call search_sop SEPARATELY for each topic (one topic per search):
   a) "<mission type> battery requirement"
   b) "<mission type> wind and weather limits"
   c) "<site> site rules"
   d) "<drone id> incident reports"
   Company SOP rules are stricter than general rules.
4. Only create a mission if it follows ALL rules. Otherwise explain why not.
5. Final answer: short, with reasons, and cite the SOP source file names you used."""

MISSION_LIMITS = {
    "inspection": {"min_battery": 60, "max_wind": 25},
    "patrol":     {"min_battery": 50, "max_wind": 25},
    "survey":     {"min_battery": 70, "max_wind": 15},
    "emergency":  {"min_battery": 30, "max_wind": 25},
}


def create_mission_safe(drone_id, site, task_type):
    limits = MISSION_LIMITS.get(task_type)
    if limits is None:
        return {"created": False, "problems": [f"Unknown task type '{task_type}'"]}
    problems = []
    drone = FLEET.get(drone_id, {})
    weather = WEATHER.get(site, {})
    if drone.get("battery", 0) < limits["min_battery"]:
        problems.append(f"{task_type} needs battery >= {limits['min_battery']}% (battery_policy.md)")
    if weather.get("wind_kmph", 999) >= limits["max_wind"]:
        problems.append(f"{task_type} needs wind < {limits['max_wind']} km/h, "
                        f"now {weather.get('wind_kmph')} (weather_policy.md)")
    if problems:
        return {"created": False, "problems": problems}
    return create_mission(drone_id, site, task_type)


TOOL_REGISTRY["create_mission"] = create_mission_safe


# ======================= FIX 2: nudge node =======================
# ===== FIX 2: never stop at "just a plan" + a stronger test =====
from langgraph.graph import StateGraph, START, END

NUDGE = ("Continue. Do not stop at the plan. Execute it now by calling the tools, "
         "then give the final answer.")


def used_any_tool(state):
    return any(m.get("role") == "tool" for m in state["messages"])


def route_after_agent(state):
    last = state["messages"][-1]
    if state["steps"] >= MAX_STEPS:
        return "done"                                   # safety limit
    if last.get("tool_calls"):
        return "use_tools"
    if not used_any_tool(state):
        return "nudge"                                  # only planned, did nothing -> push it
    return "done"                                       # real final answer


def nudge_node(state):
    return {"messages": [{"role": "user", "content": NUDGE}]}


builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)
builder.add_node("nudge", nudge_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent,
                              {"use_tools": "tools", "nudge": "nudge", "done": END})
builder.add_edge("tools", "agent")
builder.add_edge("nudge", "agent")
graph = builder.compile()


def run_graph(goal):
    """Same as before, but also RETURNS all messages so we can test them."""
    print(f"\n🎯 GOAL: {goal}")
    all_messages = [{"role": "system", "content": AGENT_PROMPT},
                    {"role": "user", "content": goal}]
    for update in graph.stream({"messages": list(all_messages), "steps": 0}, stream_mode="updates"):
        for node_name, change in update.items():
            for m in change.get("messages", []):
                all_messages.append(m)
                if node_name == "agent":
                    if m.get("content"):
                        print(f"💭 [agent] {m['content'].strip()[:300]}")
                    for tc in m.get("tool_calls", []):
                        print(f"   ➡️ wants {tc['function']['name']}({tc['function']['arguments']})")
                elif node_name == "nudge":
                    print("👉 [nudge] agent only planned, pushing it to act")
                else:
                    print(f"🔧 [tools] {m['content'][:200]}")
    return all_messages


def tools_called(messages):
    return [tc["function"]["name"] for m in messages for tc in m.get("tool_calls", [])]




def tools_called(messages):
    return [tc["function"]["name"] for m in messages for tc in m.get("tool_calls", [])]


# ======================= PHASE 5: MEMORY =======================
# ================== PHASE 5: MEMORY (short-term + long-term) ==================
# Run order: Phase 0+1 -> Phase 2 -> Phase 3 -> patient-call_llm FIX -> Phase 4 -> FIX 1 -> FIX 2 -> this cell
import sqlite3, json, operator
from datetime import datetime
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver


FRESH_START = globals().get("FRESH_START", True)    # True = wipe old memory for a clean demo. Set False to keep memory between runs.

# ---------- 1. LONG-TERM MEMORY: a small SQLite database file on disk ----------
db = sqlite3.connect("skyops_memory.db", check_same_thread=False)
if FRESH_START:
    db.execute("DROP TABLE IF EXISTS missions")
    db.execute("DROP TABLE IF EXISTS notes")
db.execute("""CREATE TABLE IF NOT EXISTS missions (
    time TEXT, mission_id TEXT, drone_id TEXT, site TEXT, task_type TEXT, created INTEGER, details TEXT)""")
db.execute("CREATE TABLE IF NOT EXISTS notes (time TEXT, note TEXT)")
db.commit()


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


# a) Every mission attempt is saved AUTOMATICALLY by code (the LLM cannot forget to log)
def create_mission_logged(drone_id, site, task_type):
    result = create_mission_safe(drone_id, site, task_type)
    db.execute("INSERT INTO missions VALUES (?,?,?,?,?,?,?)",
               (now(), result.get("mission_id", "-"), drone_id, site, task_type,
                int(result.get("created", False)), json.dumps(result.get("problems", []))))
    db.commit()
    return result


# b) The agent can READ past missions
def get_mission_history(site=None, drone_id=None, limit=5):
    sql, args = "SELECT * FROM missions WHERE 1=1", []
    if site:
        sql += " AND site = ?"; args.append(site)
    if drone_id:
        sql += " AND drone_id = ?"; args.append(drone_id)
    rows = db.execute(sql + " ORDER BY rowid DESC LIMIT ?", args + [int(limit)]).fetchall()
    cols = ["time", "mission_id", "drone_id", "site", "task_type", "created", "problems"]
    return {"missions": [dict(zip(cols, r)) for r in rows] or "no missions found"}


# c) The agent can SAVE operator preferences / facts to remember for the future
def remember_note(note):
    db.execute("INSERT INTO notes VALUES (?,?)", (now(), note))
    db.commit()
    return {"saved": True, "note": note}


def load_notes():
    return [r[0] for r in db.execute("SELECT note FROM notes ORDER BY rowid").fetchall()]


TOOL_REGISTRY.update({"create_mission": create_mission_logged,
                      "get_mission_history": get_mission_history,
                      "remember_note": remember_note})
AGENT_TOOLS = [t for t in AGENT_TOOLS
               if t["function"]["name"] not in ("get_mission_history", "remember_note")] + [
    make_tool("get_mission_history", "Read past mission attempts (created or refused) from the mission log.",
              {"site": {"type": "string"}, "drone_id": {"type": "string"},
               "limit": {"type": "integer", "description": "How many recent records, default 5"}}, []),
    make_tool("remember_note", "Save an operator preference or important fact for future conversations.",
              {"note": {"type": "string"}}, ["note"]),
]

MEMORY_RULES = """
Memory:
- Use get_mission_history when the operator asks about past missions.
- When the operator says "remember ..." or states a lasting preference, call remember_note.
- Follow the saved operator notes listed below."""


def system_prompt_with_notes():
    notes = load_notes()
    notes_text = "\n".join(f"- {n}" for n in notes) if notes else "- (none yet)"
    return AGENT_PROMPT + MEMORY_RULES + "\nSaved operator notes:\n" + notes_text


# ---------- 2. SHORT-TERM MEMORY: LangGraph checkpointer remembers each conversation (thread) ----------
class MemoryState(TypedDict):
    messages: Annotated[list, operator.add]
    steps: int
    nudges: int
    turn_start: int          # where this turn's messages begin


def route_memory(state):
    last = state["messages"][-1]
    if state["steps"] >= MAX_STEPS:
        return "done"
    if last.get("tool_calls"):
        return "use_tools"
    acted = any(m.get("role") == "tool" for m in state["messages"][state["turn_start"]:])
    if not acted and state["nudges"] < 1:
        return "nudge"
    return "done"


def nudge_once(state):
    return {"messages": [{"role": "user", "content": NUDGE}], "nudges": state["nudges"] + 1}


# Wrappers WITHOUT the old "AgentState" type hint, so LangGraph passes the full MemoryState
def memory_agent(state):
    return agent_node(state)


def memory_tools(state):
    return tools_node(state)


mb = StateGraph(MemoryState)
mb.add_node("agent", memory_agent)
mb.add_node("tools", memory_tools)
mb.add_node("nudge", nudge_once)
mb.add_edge(START, "agent")
mb.add_conditional_edges("agent", route_memory, {"use_tools": "tools", "nudge": "nudge", "done": END})
mb.add_edge("tools", "agent")
mb.add_edge("nudge", "agent")
memory_graph = mb.compile(checkpointer=InMemorySaver())     # <-- this line gives short-term memory


def ask(text, thread="operator-1"):
    """Send one message in a conversation. Same thread = the agent remembers earlier turns."""
    config = {"configurable": {"thread_id": thread}}
    old = memory_graph.get_state(config).values.get("messages", [])
    new_msgs = [] if old else [{"role": "system", "content": system_prompt_with_notes()}]
    new_msgs.append({"role": "user", "content": text})
    print(f"\n🧑 [{thread}] {text}")
    start = {"messages": new_msgs, "steps": 0, "nudges": 0, "turn_start": len(old)}
    for update in memory_graph.stream(start, config, stream_mode="updates"):
        for node_name, change in update.items():
            for m in change.get("messages", []):
                if node_name == "agent":
                    for tc in m.get("tool_calls", []):
                        print(f"   🔧 {tc['function']['name']}({tc['function']['arguments']})")
                    if m.get("content") and not m.get("tool_calls"):
                        print(f"🤖 {m['content'].strip()[:500]}")
                elif node_name == "nudge":
                    print("   👉 nudge")
    return memory_graph.get_state(config).values["messages"][-1].get("content")



# ======================= PHASE 6: VISION =======================
# ================== PHASE 6: VISION AGENT (VLM) - the agent looks at drone images ==================
# Run after Phase 5 (re-uses client, MODEL, call_llm, ask(), memory, tools).
import base64, json, os, time
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from PIL import Image, ImageDraw


# ---------- 1. Make fake drone images (in real life: the drone camera uploads these) ----------
os.makedirs("drone_images", exist_ok=True)


def draw_solar_farm(path, defect=False):
    img = Image.new("RGB", (640, 400), (110, 140, 90))                 # grass
    d = ImageDraw.Draw(img)
    for row in range(3):
        for col in range(6):
            x, y = 30 + col * 100, 40 + row * 115
            d.rectangle([x, y, x + 90, y + 100], fill=(20, 40, 110), outline=(200, 200, 210), width=3)
            for k in range(1, 4):                                       # cell lines
                d.line([x, y + k * 25, x + 90, y + k * 25], fill=(60, 80, 150))
                d.line([x + k * 22, y, x + k * 22, y + 100], fill=(60, 80, 150))
    if defect:
        x, y = 330, 155                                                 # row 2, panel 4 -> crack
        d.line([x + 10, y + 5, x + 45, y + 50, x + 30, y + 95], fill=(240, 240, 240), width=4)
        d.line([x + 45, y + 50, x + 85, y + 70], fill=(240, 240, 240), width=3)
        d.ellipse([260, 270, 300, 310], fill=(255, 120, 0))             # row 3, panel 3 -> hot spot
    img.save(path)


def draw_perimeter(path):
    img = Image.new("RGB", (640, 400), (120, 150, 95))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 640, 120], fill=(150, 150, 150))                # restricted zone (gravel)
    d.text((10, 10), "RESTRICTED - SUBSTATION", fill=(200, 0, 0))
    for x in range(0, 640, 30):                                        # fence
        d.line([x, 120, x, 150], fill=(60, 60, 60), width=3)
    d.line([0, 125, 640, 125], fill=(60, 60, 60), width=2)
    d.line([0, 145, 640, 145], fill=(60, 60, 60), width=2)
    cx, cy = 400, 60                                                    # a person INSIDE the restricted zone
    d.ellipse([cx - 8, cy - 30, cx + 8, cy - 14], fill=(230, 190, 150))
    d.line([cx, cy - 14, cx, cy + 15], fill=(30, 30, 200), width=5)
    d.line([cx, cy - 5, cx - 14, cy + 5], fill=(30, 30, 200), width=4)
    d.line([cx, cy - 5, cx + 14, cy + 5], fill=(30, 30, 200), width=4)
    d.line([cx, cy + 15, cx - 10, cy + 35], fill=(20, 20, 20), width=4)
    d.line([cx, cy + 15, cx + 10, cy + 35], fill=(20, 20, 20), width=4)
    img.save(path)


IMAGES = {
    "Site A": ["drone_images/siteA_panels_1.png", "drone_images/siteA_panels_2.png"],
    "Site B": ["drone_images/siteB_perimeter.png"],
}
draw_solar_farm(IMAGES["Site A"][0], defect=False)
draw_solar_farm(IMAGES["Site A"][1], defect=True)
draw_perimeter(IMAGES["Site B"][0])
print("🖼️ Created images:", [p for v in IMAGES.values() for p in v])



# ---------- 2. The output shape we want from the VLM ----------
class Finding(BaseModel):
    type: str = Field(description="e.g. crack, hotspot, dirt, person, vehicle, fence damage")
    location: str = Field(description="where in the image, e.g. 'row 2, panel 4' or 'top right'")
    severity: Literal["low", "medium", "high"]


class ImageReport(BaseModel):
    findings: list[Finding] = Field(default_factory=list)
    summary: str
    confidence: float = Field(ge=0, le=1, description="0 to 1, how sure you are")
    needs_human_review: bool


VISION_PROMPT = f"""You are a drone image inspector for industrial sites.
Look carefully at the image and report problems (cracks, hot spots, damage, people or vehicles
in restricted areas). If everything looks normal, return an empty findings list.
Set needs_human_review=true if any finding is high severity OR your confidence is below 0.7.
Return ONLY JSON matching this schema:
{json.dumps(ImageReport.model_json_schema())}"""


def image_to_data_url(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


# ---------- 3. The VLM call: image + question -> validated JSON (with retry, like Phase 0) ----------
def analyze_drone_image(image_path, focus="general inspection"):
    if not os.path.exists(image_path):
        return {"error": f"Image not found: {image_path}"}
    messages = [
        {"role": "system", "content": VISION_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": f"Focus: {focus}. Image file: {os.path.basename(image_path)}"},
            {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
        ]},
    ]
    for attempt in range(1, 4):
        time.sleep(MIN_GAP_SECONDS)                                     # be gentle with the free quota
        raw = chat(messages, temperature=0)
        try:
            report = ImageReport.model_validate(json.loads(clean_json(raw)))
            # Safety rule in CODE: high severity or low confidence -> human must look
            if report.confidence < 0.7 or any(f.severity == "high" for f in report.findings):
                report.needs_human_review = True
            return {"image": image_path, **report.model_dump()}
        except (json.JSONDecodeError, ValidationError) as err:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Invalid JSON: {err}. Return only valid JSON."})
    return {"image": image_path, "error": "Could not get a valid report from the VLM"}



def list_inspection_images(site):
    if site not in IMAGES:
        return {"error": f"No images for '{site}'. Sites with images: {list(IMAGES)}"}
    return {"site": site, "images": IMAGES[site]}


TOOL_REGISTRY.update({"list_inspection_images": list_inspection_images,
                      "analyze_drone_image": analyze_drone_image})
AGENT_TOOLS = [t for t in AGENT_TOOLS
               if t["function"]["name"] not in ("list_inspection_images", "analyze_drone_image")] + [
    make_tool("list_inspection_images", "List image files captured by drones at a site.",
              {"site": {"type": "string"}}, ["site"]),
    make_tool("analyze_drone_image",
              "Look at one drone image with a vision model. Returns findings, severity, confidence.",
              {"image_path": {"type": "string"},
               "focus": {"type": "string", "description": "what to look for, e.g. 'solar panel defects'"}},
              ["image_path"]),
]


# ======================= PHASE 7: MULTI-AGENT TEAM =======================
# ============ PHASE 7: MULTI-AGENT TEAM ============
# Supervisor + Planner + Safety + Vision + Executor
# Run AFTER the Phase 6 cell.
import json
import operator
import time
from typing import Annotated, TypedDict, Literal, Optional
from pydantic import BaseModel, ValidationError
from langgraph.graph import StateGraph, START, END


TOOLS_BY_NAME = {t["function"]["name"]: t for t in AGENT_TOOLS}


# ---------- 1. Small ReAct worker with LIMITED tools ----------
def run_specialist(name, system_prompt, allowed_tools, task,
                   max_steps=6):
    schemas = [TOOLS_BY_NAME[t] for t in allowed_tools]
    msgs = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": task}]
    nudged = False
    for _ in range(max_steps):
        msg = call_llm(msgs, schemas)
        msgs.append(safe_dump(msg))
        if not msg.tool_calls:
            acted = any(m.get("role") == "tool" for m in msgs)
            if not nudged and not acted:
                nudged = True
                msgs.append({"role": "user", "content": NUDGE})
                continue
            return msg.content or ""
        for tc in msg.tool_calls:
            tool = tc.function.name
            args = tc.function.arguments
            if tool not in allowed_tools:
                # LEAST PRIVILEGE: block tools that are not its job
                err = name + " is not allowed to use " + tool
                result = json.dumps({"error": err})
                print("      🚫", name, "tried", tool, "-> BLOCKED")
            else:
                result = run_tool(tool, args)
                print("      🔧", name, "->", tool, args)
            msgs.append({"role": "tool", "tool_call_id": tc.id,
                         "content": result})
    return '{"error": "specialist ran out of steps"}'


def parse_json_or_none(text):
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        return json.loads(clean_json(text[start:end]))
    except Exception:
        return None


# ---------- 2. The specialists (one job, only its tools) ----------
PLANNER_PROMPT = """You are the PLANNER agent for drone operations.
Find the best drone for the requested mission using the tools.
You do NOT create missions. Prefer the drone with the highest battery.
Your final answer must be ONLY JSON like:
{"drone_id": "D1", "site": "Site A", "task_type": "inspection",
 "reason": "..."}
task_type is one of: inspection, patrol, survey, emergency.
If no drone is usable, use "drone_id": null and explain in reason."""
PLANNER_TOOLS = ["list_sites", "get_fleet_status",
                 "get_drone_details", "get_mission_history"]

SAFETY_PROMPT = """You are the SAFETY OFFICER agent.
You review a proposed drone mission. Check live weather and airspace.
Search the SOP documents SEPARATELY for:
1) the battery rule for this mission type
2) the wind/weather rule for this mission type
3) the site rules
4) incident reports for this drone
Be strict. Your final answer must be ONLY JSON like:
{"approved": true, "reasons": ["..."], "sources": ["file.md"]}"""
SAFETY_TOOLS = ["get_weather", "check_no_fly_zone",
                "get_drone_details", "search_sop"]

VISION_AGENT_PROMPT = """You are the VISION agent.
List the images for the site and analyse every image.
Final answer: a short list of findings with location and severity,
and say if a human must review."""
VISION_TOOLS = ["list_inspection_images", "analyze_drone_image"]


# ---------- 3. SHARED STATE: the team whiteboard ----------
class TeamState(TypedDict):
    goal: str
    log: Annotated[list, operator.add]   # agent-to-agent messages
    proposal: Optional[dict]
    safety: Optional[dict]
    vision: Optional[str]
    mission: Optional[dict]
    next: str
    instruction: str
    rounds: int


def say(sender, receiver, content):
    print("   📨", sender, "→", receiver + ":", str(content)[:220])
    return [{"from": sender, "to": receiver, "content": content}]


def call_chat(messages):
    time.sleep(MIN_GAP_SECONDS)
    return chat(messages, temperature=0)


def board_summary(s):
    board = {"goal": s["goal"],
             "proposal": s["proposal"],
             "safety_review": s["safety"],
             "mission": s["mission"],
             "vision_report": s["vision"]}
    return json.dumps(board, indent=1)


# ---------- 4. SUPERVISOR: decides who works next ----------
class Decision(BaseModel):
    next: Literal["planner", "safety", "execute", "vision", "finish"]
    instruction: str


SUPERVISOR_PROMPT = """You are the SUPERVISOR of a drone operations team.
Team members:
- planner: picks the best drone (cannot create missions)
- safety: reviews the proposal against live data and SOPs
- execute: creates the mission (only works if safety approved)
- vision: analyses drone images of a site
- finish: end the job
Rules:
- planner before safety; safety must approve before execute
- never execute twice
- use vision only if the goal asks about images, defects or security
- finish when every part of the goal is done or it is impossible
Reply ONLY JSON like: {"next": "planner", "instruction": "..."}"""


def fallback_decision(s):
    """If the supervisor LLM returns rubbish, use a fixed safe order."""
    if not s["proposal"]:
        return "planner"
    if not s["safety"]:
        return "safety"
    if s["safety"].get("approved") and not s["mission"]:
        return "execute"
    return "finish"


def supervisor_node(s):
    round_no = s["rounds"] + 1
    if s["rounds"] >= 7:                     # team-wide safety limit
        return {"next": "finish", "instruction": "round limit",
                "rounds": round_no}
    board = "Current whiteboard: " + board_summary(s)
    raw = call_chat([{"role": "system", "content": SUPERVISOR_PROMPT},
                     {"role": "user", "content": board}])
    try:
        d = Decision.model_validate(parse_json_or_none(raw) or {})
        nxt, instr = d.next, d.instruction
    except ValidationError:
        nxt, instr = fallback_decision(s), "(fallback rule used)"
    approved = (s["safety"] or {}).get("approved")
    if nxt == "execute" and not approved:     # rule enforced in CODE
        nxt = fallback_decision(s)
        instr = "execute blocked: no safety approval"
    print("")
    print("🧭 SUPERVISOR round", round_no, "→", nxt + ":", instr[:150])
    return {"next": nxt, "instruction": instr, "rounds": round_no,
            "log": say("supervisor", nxt, instr)}


# ---------- 5. WORKER NODES ----------
def make_task(s):
    return "Goal: " + s["goal"] + " | Supervisor says: " + \
        s["instruction"]


def planner_node(s):
    out = run_specialist("planner", PLANNER_PROMPT,
                         PLANNER_TOOLS, make_task(s))
    proposal = parse_json_or_none(out)
    if not proposal:
        proposal = {"drone_id": None, "reason": out[:300]}
    return {"proposal": proposal, "safety": None,
            "log": say("planner", "supervisor", proposal)}


def safety_node(s):
    task = ("Review this proposal: " + json.dumps(s["proposal"])
            + " | Goal: " + s["goal"])
    out = run_specialist("safety", SAFETY_PROMPT, SAFETY_TOOLS, task)
    review = parse_json_or_none(out)
    if not review or not isinstance(review.get("approved"), bool):
        # FAIL-SAFE: an unclear answer counts as REJECTED
        review = {"approved": False,
                  "reasons": ["Safety review unclear, rejected"]}
    return {"safety": review,
            "log": say("safety", "supervisor", review)}


def execute_node(s):
    p = s["proposal"] or {}
    approved = (s["safety"] or {}).get("approved")
    if not approved or not p.get("drone_id"):
        result = {"created": False,
                  "problems": ["not approved by safety"]}
    else:
        result = create_mission_logged(p["drone_id"], p["site"],
                                       p["task_type"])
    return {"mission": result,
            "log": say("executor", "supervisor", result)}


def vision_node(s):
    out = run_specialist("vision", VISION_AGENT_PROMPT,
                         VISION_TOOLS, make_task(s))
    return {"vision": out, "log": say("vision", "supervisor", out)}


def report_node(s):
    rules = ("Write a short final report for the drone operator "
             "(max 8 lines). Say what was done, what was refused "
             "and why, and any image findings.")
    text = call_chat([{"role": "system", "content": rules},
                      {"role": "user", "content": board_summary(s)}])
    print("")
    print("📄 FINAL REPORT")
    print(text)
    return {"log": say("reporter", "operator", text)}


# ---------- 6. THE TEAM GRAPH ----------
tb = StateGraph(TeamState)
tb.add_node("supervisor", supervisor_node)
tb.add_node("planner", planner_node)
tb.add_node("safety", safety_node)
tb.add_node("execute", execute_node)
tb.add_node("vision", vision_node)
tb.add_node("report", report_node)

tb.add_edge(START, "supervisor")
tb.add_conditional_edges(
    "supervisor",
    lambda s: s["next"],
    {"planner": "planner", "safety": "safety", "execute": "execute",
     "vision": "vision", "finish": "report"})
for worker in ["planner", "safety", "execute", "vision"]:
    tb.add_edge(worker, "supervisor")        # every worker reports back
tb.add_edge("report", END)
team = tb.compile()



# ---------- 7. RUN THE TEAM ----------
def run_team(goal):
    reset_world()
    print("=" * 60)
    print("🎯 TEAM GOAL:", goal)
    start = {"goal": goal, "log": [], "proposal": None,
             "safety": None, "vision": None, "mission": None,
             "next": "", "instruction": "", "rounds": 0}
    final = team.invoke(start)
    print("")
    print("📋 Missions created:", MISSIONS or "none")
    return final



TEAM_GOALS = [
    "Inspect the solar panels at Site A: create an inspection mission with a safe drone, "
    "and check the latest Site A images for defects.",
    "Run a survey mission at Site B.",
]
print("✅ SkyOps core loaded. Model:", MODEL)
