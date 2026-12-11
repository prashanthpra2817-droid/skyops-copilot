"""Run the full SkyOps Copilot demo from the command line.

    cp .env.example .env      # add your key
    python run_demo.py
"""
import os
import runpy

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

# 1. Load all building blocks (tools, RAG, memory, vision, multi-agent team)
core = runpy.run_path("skyops_core.py")

# 2. Start the API, run one mission with human approval, show the results
runpy.run_path("phase8_api.py", init_globals=core)
