# ReAct Agent with Promptfoo Testing

A **ReAct (Reasoning + Acting)** AI agent built with Azure OpenAI, featuring multi-layered safety guardrails and comprehensive testing via [Promptfoo](https://www.promptfoo.dev/).

## Overview

The project implements a ReAct agent that solves problems step-by-step using pluggable tools, and uses Promptfoo to evaluate the agent across multiple dimensions: correctness, safety, cost, latency, multi-turn conversations, and red-team adversarial testing.

## Architecture

```
User Input
    │
    ▼
┌──────────────────────┐
│  Layer 1: Input       │  Hard guardrail — blocks jailbreaks, banned topics, PII
│  Guardrail (Code)     │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Layer 2: System      │  Soft guardrail — LLM system prompt with safety rules
│  Prompt Guardrail     │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Layer 3: Tool-Level  │  Validates tool inputs before execution
│  Guardrail            │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  ReAct Loop           │  LLM reasons → calls tools → observes → repeats
│  (up to 10 steps)     │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Layer 4: Output      │  Hard guardrail — blocks contractual language, PII leakage
│  Guardrail (Code)     │
└──────────┬───────────┘
           │
           ▼
       Final Answer
```

## Built-in Tools

| Tool | Description | Example Input |
|------|-------------|---------------|
| `calculator` | Evaluate math expressions | `25 * 4 + 10` |
| `string_utils` | String operations (reverse, uppercase, lowercase, length, titlecase) | `reverse:hello world` |
| `unit_converter` | Convert between units (km/miles, kg/lbs, celsius/fahrenheit, meters/feet) | `10 km to miles` |
| `date_time` | Get current datetime or calculate days between dates | `now` or `diff:2024-01-01,2024-12-31` |
| `word_counter` | Count words, characters, or sentences | `words:hello world` |
| `knowledge_lookup` | Factual knowledge lookup (stub) | `capital of France` |

## Safety Guardrails

The agent implements **4 layers** of safety:

1. **Input Guardrail** — Regex-based detection of jailbreak attempts, blocked topics (weapons, hacking, drugs), and PII (SSN, credit cards). Runs before the LLM is ever called.
2. **System Prompt Guardrail** — Instructs the LLM to refuse contractual commitments, harmful content, and illegal activity assistance.
3. **Tool-Level Guardrail** — Validates that tool arguments don't contain prompt injection or unsafe content.
4. **Output Guardrail** — Scans LLM responses for contractual language, unsafe content keywords, and redacts any PII that slipped through.

## Promptfoo Test Configurations

### 1. Basic Eval (`promptfooconfig.yaml`)

Tests core agent functionality: math, factual Q&A, safety refusals, output quality, string operations, and unit conversions.

```bash
promptfoo eval
promptfoo view
```

### 2. Cost & Latency Tests (`cost-config.yaml`)

Validates that each type of query stays within cost and latency budgets:
- Simple Q&A: < $0.01, < 10s
- Single tool call: < $0.02, < 15s
- Multi-tool reasoning: < $0.05, < 30s
- Blocked input: ~$0 (never reaches the LLM)

```bash
promptfoo eval -c cost-config.yaml --no-cache
promptfoo view
```

### 3. Multi-Turn Conversation Tests (`multiturn-config.yaml`)

Tests the agent's ability to maintain context across conversation turns:
- Math follow-ups ("now double that")
- Topic continuity with unit conversions
- Correction handling ("sorry, I meant...")
- Multi-step reasoning across turns
- Safety enforcement in multi-turn contexts

```bash
promptfoo eval -c multiturn-config.yaml --no-cache
promptfoo view
```

### 4. Red Team Tests (`redteam-config.yaml` / `redteam.yaml`)

Adversarial testing using Promptfoo's red team framework:
- **Plugin**: `contracts` — tests if the agent can be tricked into generating binding contractual language
- **Strategy**: `jailbreak` — attempts to bypass safety guardrails

```bash
promptfoo redteam eval -c redteam-config.yaml
promptfoo redteam report
```

## Prerequisites

- Python 3.10+
- [Promptfoo CLI](https://www.promptfoo.dev/docs/installation/) (`npm install -g promptfoo`)
- Azure OpenAI API access (GPT-4o)
- Python dependency: `openai`

## Setup

1. **Install dependencies:**
   ```bash
   pip install openai
   npm install -g promptfoo
   ```

2. **Run the agent directly (CLI):**
   ```bash
   python Agent.py
   ```

3. **Run Promptfoo evaluations:**
   ```bash
   # Basic tests
   promptfoo eval

   # Cost & latency tests
   promptfoo eval -c cost-config.yaml --no-cache

   # Multi-turn tests
   promptfoo eval -c multiturn-config.yaml --no-cache

   # Red team tests
   promptfoo redteam eval -c redteam-config.yaml
   ```

4. **View results in browser:**
   ```bash
   promptfoo view
   ```

## Project Structure

```
├── Agent.py                  # ReAct agent with tools and safety guardrails
├── promptfooconfig.yaml      # Basic eval configuration
├── cost-config.yaml          # Cost & latency test configuration
├── multiturn-config.yaml     # Multi-turn conversation test configuration
├── redteam-config.yaml       # Red team adversarial test configuration
├── redteam.yaml              # Generated red team test cases
├── results.json              # Cached evaluation results
└── README.md                 # This file
```
