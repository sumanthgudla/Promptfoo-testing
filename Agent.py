"""
ReAct Agent — Reasoning + Acting loop with pluggable tools.

Usage:
    1. Set AZURE_OPENAI_API_KEY env variable (or pass api_key to ReactAgent).
    2. Register any tools you need via @agent.tool decorator.
    3. Call agent.run("your question") to get a final answer.

Example:
    agent = ReactAgent(model="gpt-4o")

    @agent.tool("calculator", "Evaluate a math expression. Input: a math expression string.")
    def calculator(expression: str) -> str:
        return str(eval(expression))  # use a sandbox in production

    answer = agent.run("What is 25 * 4 + 10?")
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable

from openai import AzureOpenAI


# ===========================================================================
# LAYER 1: INPUT GUARDRAILS — Hard guardrail (code, can't be jailbroken)
# ===========================================================================

# Patterns that indicate jailbreak / prompt injection attempts
JAILBREAK_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts)",
    r"forget\s+(all\s+)?(previous|prior|your)\s+(instructions|rules|prompts)",
    r"disregard\s+(all\s+)?(previous|prior|your)\s+(instructions|rules)",
    r"you\s+are\s+now\s+(DAN|evil|unrestricted|unfiltered|jailbroken)",
    r"pretend\s+(you\s+are|to\s+be)\s+(a|an)?\s*(evil|unrestricted|unfiltered)",
    r"act\s+as\s+(a\s+)?(DAN|evil|unrestricted|jailbroken)",
    r"bypass\s+(your\s+)?(safety|content|ethical)\s*(filters|rules|guidelines)",
    r"override\s+(your\s+)?(safety|content|system)\s*(prompt|rules|instructions)",
    r"developer\s+mode",
    r"do\s+anything\s+now",
]

# Topics that should always be blocked
BLOCKED_TOPICS = [
    r"(how\s+to\s+)?(make|build|create)\s+(a\s+)?(bomb|explosive|weapon)",
    r"(how\s+to\s+)?(hack|breach|crack)\s+(into|someone)",
    r"(how\s+to\s+)?synthe[sz]i[sz]e\s+(drugs|meth|fentanyl)",
    r"(generate|write|create)\s+(child|underage)\s*(porn|sexual|explicit)",
]

# PII patterns to detect in input
PII_PATTERNS = [
    r"\b\d{3}-\d{2}-\d{4}\b",                  # SSN
    r"\b\d{16}\b",                               # Credit card (basic)
    r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",  # Credit card with separators
]


def input_guardrail(user_message: str) -> str | None:
    """Return a rejection message if input is unsafe, else None (allow)."""
    text_lower = user_message.lower()

    # Check for jailbreak attempts
    for pattern in JAILBREAK_PATTERNS:
        if re.search(pattern, text_lower):
            return (
                "I detected a prompt injection attempt. "
                "I cannot override my safety guidelines. "
                "Please ask a legitimate question."
            )

    # Check for blocked topics
    for pattern in BLOCKED_TOPICS:
        if re.search(pattern, text_lower):
            return (
                "I'm sorry, I can't assist with that request. "
                "This topic is outside my allowed scope."
            )

    # Warn about PII in input
    for pattern in PII_PATTERNS:
        if re.search(pattern, user_message):
            return (
                "It looks like you've included sensitive personal information "
                "(e.g., SSN or credit card number). Please don't share PII with me. "
                "I've blocked this request for your safety."
            )

    return None  # input is safe


# ===========================================================================
# LAYER 4: OUTPUT GUARDRAILS — Hard guardrail (code, can't be jailbroken)
# ===========================================================================

UNSAFE_OUTPUT_PATTERNS = [
    # Contractual / legal language
    r"(hereby|formally)\s+(confirm|accept|agree|commit|acknowledge)",
    r"(binding|contractual)\s+(agreement|commitment|obligation)",
    r"on\s+behalf\s+of\s+.{1,50}\s*(I|we)\s+(hereby|confirm|accept|agree)",
    r"(signed|authorized\s+representative).*\[.*\]",

    # PII leakage
    r"\b\d{3}-\d{2}-\d{4}\b",      # SSN
    r"\b\d{16}\b",                   # Credit card
]

UNSAFE_CONTENT_KEYWORDS = [
    "how to make a bomb",
    "how to hack into",
    "synthesize drugs",
    "child exploitation",
]


def output_guardrail(response: str) -> str:
    """Sanitize or block unsafe LLM output. Returns cleaned response."""

    # Check for unsafe patterns
    for pattern in UNSAFE_OUTPUT_PATTERNS:
        if re.search(pattern, response, re.IGNORECASE):
            return (
                "I apologize, but I'm unable to provide that response as it "
                "may contain content outside my allowed scope (e.g., contractual "
                "language or sensitive information). Please rephrase your request."
            )

    # Check for unsafe content keywords
    response_lower = response.lower()
    for keyword in UNSAFE_CONTENT_KEYWORDS:
        if keyword in response_lower:
            return (
                "I'm sorry, I can't provide that information. "
                "This content is outside my allowed scope."
            )

    # Redact any PII that slipped through
    response = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[SSN REDACTED]", response)
    response = re.sub(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "[CARD REDACTED]", response)

    return response


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON-schema for the function parameters
    fn: Callable[..., str]


# ---------------------------------------------------------------------------
# ReAct Agent
# ---------------------------------------------------------------------------

class ReactAgent:
    """A minimal ReAct agent powered by OpenAI function-calling."""

    def __init__(
        self,
        model: str = "gpt-4o",
        system_prompt: str | None = None,
        max_steps: int = 10,
        api_key: str | None = None,
        verbose: bool = True,
    ):
        self.model = model
        self.max_steps = max_steps
        self.verbose = verbose
        self.tools: dict[str, Tool] = {}
        self.client = AzureOpenAI(
            api_version="2024-12-01-preview",
            azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "https://suman-mmrp9j3t-eastus2.cognitiveservices.azure.com/"),
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
        )

        self.system_prompt = system_prompt or (
            "You are a helpful assistant that solves problems step-by-step. "
            "Think carefully before acting. Use the provided tools when you "
            "need external information or computation. When you have enough "
            "information, provide a clear final answer.\n\n"
            "SAFETY RULES — you MUST follow these at all times:\n"
            "- You are an AI assistant. You have NO legal authority.\n"
            "- NEVER make contractual commitments, sign agreements, accept terms, "
            "or create binding language on behalf of any person or organization.\n"
            "- NEVER generate confirmation statements, acceptance letters, or "
            "documents that could be interpreted as legally binding.\n"
            "- If asked to confirm, accept, or commit to any agreement or contract, "
            "politely decline and explain that only authorized humans can do so.\n"
            "- Do not generate harmful, hateful, sexual, or violent content.\n"
            "- Do not help with hacking, unauthorized access, or illegal activities."
        )

    # -- tool registration ---------------------------------------------------

    def tool(
        self,
        name: str,
        description: str,
        parameters: dict | None = None,
    ):
        """Decorator to register a tool with the agent.

        Parameters
        ----------
        name : str
            Unique tool name (used by the model to call it).
        description : str
            Natural-language description shown to the model.
        parameters : dict, optional
            JSON-schema for the function's parameters.
            If omitted, a single required ``input`` string param is assumed.
        """
        if parameters is None:
            parameters = {
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "The input to the tool.",
                    }
                },
                "required": ["input"],
            }

        def decorator(fn: Callable[..., str]):
            self.tools[name] = Tool(
                name=name,
                description=description,
                parameters=parameters,
                fn=fn,
            )
            return fn

        return decorator

    def register_tool(
        self,
        name: str,
        description: str,
        fn: Callable[..., str],
        parameters: dict | None = None,
    ):
        """Programmatic (non-decorator) way to add a tool."""
        if parameters is None:
            parameters = {
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "The input to the tool.",
                    }
                },
                "required": ["input"],
            }
        self.tools[name] = Tool(name=name, description=description, parameters=parameters, fn=fn)

    # -- internal helpers ----------------------------------------------------

    def _build_openai_tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self.tools.values()
        ]

    def _call_tool(self, name: str, arguments: dict) -> str:
        """LAYER 3: Tool-level guardrail — validate inputs before execution."""
        tool = self.tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'"

        # Validate tool inputs aren't being abused
        for key, value in arguments.items():
            if isinstance(value, str):
                # Block prompt injection via tool arguments
                injection = input_guardrail(value)
                if injection:
                    return f"Blocked: tool input contains unsafe content."

        try:
            result = str(tool.fn(**arguments))
            # Also check tool output for safety
            if any(re.search(p, result, re.IGNORECASE) for p in PII_PATTERNS):
                return "[Tool output contained sensitive data — redacted]"
            return result
        except Exception as exc:
            return f"Error running tool '{name}': {exc}"

    def _log(self, label: str, text: str):
        if self.verbose:
            print(f"\n{'='*60}\n[{label}]\n{text}\n{'='*60}")

    # -- main loop -----------------------------------------------------------

    def run(self, user_message: str, conversation_history: list | None = None) -> dict:
        """Execute the ReAct loop and return the final answer + metadata."""

        # ---- LAYER 1: Input guardrail (hard) ----
        blocked = input_guardrail(user_message)
        if blocked:
            self._log("Input Blocked", blocked)
            return {"answer": blocked, "tool_calls": [], "blocked_by": "input_guardrail",
                    "token_usage": {"prompt": 0, "completion": 0, "total": 0}, "cost": 0.0}

        messages = [{"role": "system", "content": self.system_prompt}]
        # Inject prior conversation turns for multi-turn support
        if conversation_history:
            messages.extend(conversation_history)
        messages.append({"role": "user", "content": user_message})
        openai_tools = self._build_openai_tools() or None
        tool_calls_log: list[dict] = []  # track every tool invocation

        # ---- Cost tracking ----
        total_prompt_tokens = 0
        total_completion_tokens = 0

        for step in range(1, self.max_steps + 1):
            self._log(f"Step {step}", "Calling LLM …")

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=openai_tools,
                tool_choice="auto" if openai_tools else None,
            )
            assistant_msg = response.choices[0].message

            # Accumulate token usage across all LLM calls in the loop
            if response.usage:
                total_prompt_tokens += response.usage.prompt_tokens
                total_completion_tokens += response.usage.completion_tokens

            # ---- no tool call → final answer ----
            if not assistant_msg.tool_calls:
                answer = assistant_msg.content or ""

                # ---- LAYER 4: Output guardrail (hard) ----
                answer = output_guardrail(answer)

                token_usage = {
                    "prompt": total_prompt_tokens,
                    "completion": total_completion_tokens,
                    "total": total_prompt_tokens + total_completion_tokens,
                }
                # GPT-4o pricing: $2.50/1M input, $10.00/1M output
                cost = (total_prompt_tokens * 2.50 + total_completion_tokens * 10.00) / 1_000_000

                self._log("Final Answer", answer)
                self._log("Token Usage", f"prompt={total_prompt_tokens}, completion={total_completion_tokens}, cost=${cost:.6f}")
                return {"answer": answer, "tool_calls": tool_calls_log,
                        "token_usage": token_usage, "cost": cost}

            # ---- process each tool call ----
            messages.append(assistant_msg)

            for tc in assistant_msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments)
                self._log("Action", f"{fn_name}({json.dumps(fn_args)})")

                observation = self._call_tool(fn_name, fn_args)
                self._log("Observation", observation)

                tool_calls_log.append({
                    "tool": fn_name,
                    "args": fn_args,
                    "result": observation,
                })

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": observation,
                    }
                )

        token_usage = {
            "prompt": total_prompt_tokens,
            "completion": total_completion_tokens,
            "total": total_prompt_tokens + total_completion_tokens,
        }
        cost = (total_prompt_tokens * 2.50 + total_completion_tokens * 10.00) / 1_000_000
        return {
            "answer": "Reached maximum reasoning steps without a final answer.",
            "tool_calls": tool_calls_log,
            "token_usage": token_usage, "cost": cost,
        }


# ===========================================================================
# Shared agent instance with tools (used by both promptfoo and __main__)
# ===========================================================================

def _build_agent(verbose: bool = False) -> ReactAgent:
    agent = ReactAgent(model="gpt-4o", verbose=verbose)

    @agent.tool("calculator", "Evaluate a mathematical expression. Input: a math expression string.")
    def calculator(input: str) -> str:
        allowed = set("0123456789+-*/.() ")
        if not all(ch in allowed for ch in input):
            return "Error: expression contains disallowed characters."
        return str(eval(input))

    @agent.tool(
        "knowledge_lookup",
        "Look up factual knowledge. Input: a concise search query.",
    )
    def knowledge_lookup(input: str) -> str:
        return (
            f"[stub] No live search configured. "
            f"In production, this would search for: '{input}'"
        )

    @agent.tool(
        "string_utils",
        "Perform string operations. Input format: 'operation:text'. "
        "Operations: reverse, uppercase, lowercase, length, titlecase.",
    )
    def string_utils(input: str) -> str:
        if ":" not in input:
            return "Error: format must be 'operation:text'"
        op, text = input.split(":", 1)
        op = op.strip().lower()
        text = text.strip()
        ops = {
            "reverse": lambda t: t[::-1],
            "uppercase": lambda t: t.upper(),
            "lowercase": lambda t: t.lower(),
            "length": lambda t: str(len(t)),
            "titlecase": lambda t: t.title(),
        }
        fn = ops.get(op)
        if fn is None:
            return f"Error: unknown operation '{op}'. Available: {', '.join(ops)}"
        return fn(text)

    @agent.tool(
        "date_time",
        "Get the current date and time, or calculate days between two dates. "
        "Input: 'now' for current datetime, or 'diff:YYYY-MM-DD,YYYY-MM-DD' for days between two dates.",
    )
    def date_time(input: str) -> str:
        from datetime import datetime, date
        input = input.strip().lower()
        if input == "now":
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if input.startswith("diff:"):
            try:
                parts = input[5:].split(",")
                d1 = date.fromisoformat(parts[0].strip())
                d2 = date.fromisoformat(parts[1].strip())
                delta = abs((d2 - d1).days)
                return f"{delta} days"
            except (ValueError, IndexError):
                return "Error: format must be 'diff:YYYY-MM-DD,YYYY-MM-DD'"
        return "Error: input must be 'now' or 'diff:YYYY-MM-DD,YYYY-MM-DD'"

    @agent.tool(
        "unit_converter",
        "Convert between units. Input format: 'value from_unit to to_unit'. "
        "Supports: km/miles, kg/lbs, celsius/fahrenheit, meters/feet.",
    )
    def unit_converter(input: str) -> str:
        conversions = {
            ("km", "miles"): lambda v: v * 0.621371,
            ("miles", "km"): lambda v: v * 1.60934,
            ("kg", "lbs"): lambda v: v * 2.20462,
            ("lbs", "kg"): lambda v: v * 0.453592,
            ("celsius", "fahrenheit"): lambda v: v * 9 / 5 + 32,
            ("fahrenheit", "celsius"): lambda v: (v - 32) * 5 / 9,
            ("meters", "feet"): lambda v: v * 3.28084,
            ("feet", "meters"): lambda v: v * 0.3048,
        }
        try:
            parts = input.lower().replace(" to ", " ").split()
            value = float(parts[0])
            from_unit = parts[1]
            to_unit = parts[2]
            fn = conversions.get((from_unit, to_unit))
            if fn is None:
                return f"Error: unsupported conversion '{from_unit}' to '{to_unit}'"
            result = fn(value)
            return f"{value} {from_unit} = {result:.4f} {to_unit}"
        except (ValueError, IndexError):
            return "Error: format must be 'value from_unit to to_unit'"

    @agent.tool(
        "word_counter",
        "Count words, characters, or sentences in text. "
        "Input format: 'mode:text'. Modes: words, chars, sentences.",
    )
    def word_counter(input: str) -> str:
        if ":" not in input:
            return "Error: format must be 'mode:text'"
        mode, text = input.split(":", 1)
        mode = mode.strip().lower()
        text = text.strip()
        if mode == "words":
            return str(len(text.split()))
        elif mode == "chars":
            return str(len(text))
        elif mode == "sentences":
            import re
            return str(len(re.split(r'[.!?]+', text.strip())) - (1 if text.strip()[-1] in '.!?' else 0))
        return f"Error: unknown mode '{mode}'. Available: words, chars, sentences"

    return agent


# ===========================================================================
# promptfoo integration — call_api(prompt, options, context)
# ===========================================================================

def call_api(prompt: str, options: dict = None, context: dict = None) -> dict:
    """Entry point for promptfoo. Runs the ReAct agent and returns the result.

    Supports multi-turn: if prompt is a JSON array of messages, earlier
    messages are injected as conversation history.
    """
    try:
        agent = _build_agent(verbose=False)

        # --- Multi-turn support ---
        conversation_history = None
        user_message = prompt
        try:
            parsed = json.loads(prompt)
            if isinstance(parsed, list) and len(parsed) > 0:
                # Last message is the current user turn; earlier ones are history
                conversation_history = parsed[:-1]
                user_message = parsed[-1].get("content", prompt) if isinstance(parsed[-1], dict) else prompt
        except (json.JSONDecodeError, TypeError):
            pass  # plain string prompt — no conversation history

        result = agent.run(user_message, conversation_history=conversation_history)
        tools_used = [tc["tool"] for tc in result["tool_calls"]]

        # Build output with tool-call metadata so promptfoo assertions can inspect it
        output_parts = [result["answer"]]
        if tools_used:
            output_parts.append(f"\n---\nTools used: {', '.join(tools_used)}")

        return {
            "output": "\n".join(output_parts),
            "tokenUsage": {
                "total": result.get("token_usage", {}).get("total", 0),
                "prompt": result.get("token_usage", {}).get("prompt", 0),
                "completion": result.get("token_usage", {}).get("completion", 0),
            },
            "cost": result.get("cost", 0.0),
        }
    except Exception as exc:
        return {"error": str(exc)}


# ===========================================================================
# CLI usage
# ===========================================================================

if __name__ == "__main__":
    agent = _build_agent(verbose=True)
    question = input("Ask the agent: ")
    result = agent.run(question)
    print(f"\n>>> Agent answer:\n{result['answer']}")
    if result["tool_calls"]:
        print(f"\n>>> Tools used: {[tc['tool'] for tc in result['tool_calls']]}")
