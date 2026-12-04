# LangGraph Research Assistant

This project implements a multi-turn research assistant in Python using **LangGraph**. It routes user prompts through a state graph with planning, tool-based retrieval, conditional branching, error fallback, and per-thread conversation memory.

## Project Files

* `agent.py` — Graph definition, state schema, retrieval tools, routing rules, and CLI runner.
* `requirements.txt` — Python dependencies required to run the agent.
* `WRITEUP.md` — Architecture diagram, design trade-offs, bug/fix notes, and future improvements.
* `.gitignore` — Keeps local virtual environments (`.venv/`) and secret keys (`.env`) out of Git.

## How to Run It

Open the project folder in **Visual Studio Code**, open a terminal (`Ctrl + ` `), and run the commands below.

### 1. Create and Activate a Virtual Environment

```powershell
py -m venv .venv
.\.venv\Scripts\activate
