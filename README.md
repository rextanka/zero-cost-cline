# zero-cost-cline

> **Build, test, and run private AI-assisted coding agent workflows entirely on-device with zero cloud costs or API keys.**

This repository contains a comprehensive, step-by-step setup guide and technical walkthrough for configuring a fully local, private AI software engineering agent on an Apple Silicon Mac[cite: 1]. 

By pairing **Ollama** (the model server)[cite: 1] with **Cline** (the advanced VS Code agent extension)[cite: 1], this guide demonstrates how to break free from frontier model subscriptions and API paywalls[cite: 1]. You will configure a highly disciplined, human-in-the-loop agentic workflow tailored precisely for local inference hardware[cite: 1].

> 🚀 **Looking for the code?** A fully completed, working reference implementation built by following this guide can be found at [https://github.com/rextanka/avi-tree-tutorial-result.git](https://github.com/rextanka/avi-tree-tutorial-result.git).

---

## Why Use This Guide?

* **Zero API Spend:** Perfect for developers, students, and hobbyists on a budget who want to experiment with advanced agentic software engineering without recurring costs[cite: 1].
* **100% Private & Offline:** Everything runs entirely on-device[cite: 1]. No code snippets or data ever leave your machine[cite: 1].
* **Calibrated for Real Hardware:** The guide is rigorously tuned for two baseline configurations[cite: 1]:
  * **24GB Unified Memory** (e.g., MacBook Air M4) running efficient dense models[cite: 1].
  * **48GB Unified Memory** (e.g., MacBook Pro M4 Pro) running advanced coding Mixture-of-Experts (MoE) models[cite: 1].
* **Mitigates Local Model Flaws:** Local 9B–12B models can sometimes loop or hallucinate terminal commands[cite: 1]. This guide provides explicit `.clinerules`[cite: 1] and a robust Git checkpoint strategy[cite: 1] to keep your agent tightly disciplined[cite: 1].

---

## The Local Tech Stack

The tutorial implements a full-tier development environment featuring[cite: 1]:

| Layer | Tool | Purpose |
|---|---|---|
| **Agent** | [Cline](https://github.com/cline/cline) | VS Code agent extension with full terminal, read, and write tool access[cite: 1]. |
| **Model Server** | [Ollama](https://ollama.com/) | Local model engine optimized for macOS unified memory[cite: 1]. |
| **Local Models** | `gemma3:12b` / `qwen3.5:35b-coding` | Custom Modelfiles tuned with low temperatures and optimized context windows[cite: 1]. |
| **Language** | C++20 | Modern language target for the worked implementation example[cite: 1]. |
| **Build System** | CMake 3.24+ | Native build coordination[cite: 1]. |
| **Testing Layers** | GoogleTest & PyTest | A strict two-layer testing layout (Unit + Functional) to verify agent progress[cite: 1]. |

---

## Tutorial Roadmap

The companion guide walks you through a structured, multi-phase setup and practical exercise[cite: 1]:

### 1. Host Machine Prerequisites & Setup
Step-by-step installation instructions for Homebrew, CMake, Python, VS Code, and Xcode command line tools[cite: 1].

### 2. Ollama & Custom Modelfile Configuration
Learn how to write a persistent `Modelfile` to configure proper context windows (`num_ctx`), low temperatures for deterministic code generation, and keep-alive parameters (`OLLAMA_KEEP_ALIVE=-1`) to prevent annoying cold-start reload lags[cite: 1].

### 3. Agent Discipline with `.clinerules`
Configure Cline settings to strictly use an **Act-mode human-in-the-loop workflow** (avoiding local model failure loops)[cite: 1] and bootstrap a local `.clinerules` file that prevents the agent from running wild across your file system[cite: 1].

### 4. A Worked Example: The Three-Phase Agent Lifecycle
To prove the setup works, you will guide the local LLM through building a complete **AVL Tree in C++** from scratch using a strict Test-Driven Development (TDD) approach[cite: 1]:
* **Phase I (Infrastructure):** Directing the agent to establish directory hierarchies and compile clean CMake structures[cite: 1].
* **Phase II (Interface & Test Scaffolding):** Writing the rigid public C++ header contracts and establishing unit/functional tests before implementation code exists[cite: 1].
* **Phase III (Implementation & Verification):** Guiding the model through complex self-balancing tree pointer rotation logic, using automated test runs as a deterministic evaluation harness[cite: 1].

---

## Getting Started

1. Clone this repository to your Apple Silicon Mac.
2. Open the enclosed `local-llm-cline-tutorial.md` tutorial document[cite: 1].
3. Follow the prerequisites to provision your local environment and begin coding for free![cite: 1]

---
*Contributions, feedback, and model performance benchmarking updates for new Apple Silicon chips are always welcome!*
