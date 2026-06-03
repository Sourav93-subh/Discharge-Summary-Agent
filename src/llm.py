"""
LLM Caller Module — Google Gemini (google-genai SDK v2)
========================================================
Uses the current google.genai package (not the deprecated google-generativeai).
Set GEMINI_API_KEY environment variable before running.
Model: gemini-2.0-flash
"""

import os
import time
import json
import re

MAX_RETRIES = 3
RETRY_DELAYS = [2, 5, 10]
MODEL = "gemini-2.0-flash"


def call_llm(
    messages: list[dict],
    system_prompt: str,
    max_tokens: int = 2000,
    temperature: float = 0.0,
) -> str:
    """
    Call Gemini and return the text response string.
    messages: list of {"role": "user"/"assistant", "content": "..."}
    """
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not set. Run: export GEMINI_API_KEY=your-key"
        )

    client = genai.Client(api_key=api_key)

    # Build contents list for Gemini
    contents = []
    for msg in messages:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(
            role=role,
            parts=[types.Part(text=msg["content"])]
        ))

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=config,
            )
            return response.text

        except Exception as e:
            last_error = str(e)
            err_lower = last_error.lower()
            delay = RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)]

            if "quota" in err_lower or "rate" in err_lower or "429" in err_lower:
                print(f"[LLM] Rate limited. Waiting {delay*2}s... (attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(delay * 2)
            elif "500" in err_lower or "503" in err_lower:
                print(f"[LLM] Server error. Retrying in {delay}s... (attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(delay)
            else:
                print(f"[LLM] Error: {e}. Retrying in {delay}s... (attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(delay)

    raise RuntimeError(
        f"Gemini API failed after {MAX_RETRIES} attempts. Last error: {last_error}"
    )


def call_llm_json(
    messages: list[dict],
    system_prompt: str,
    max_tokens: int = 2000,
) -> dict:
    """Call LLM and parse response as JSON. Strips markdown fences if present."""
    raw = call_llm(messages, system_prompt, max_tokens)

    # Direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strip ```json ... ``` fences
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Find raw JSON object anywhere in response
    match2 = re.search(r'\{.*\}', raw, re.DOTALL)
    if match2:
        try:
            return json.loads(match2.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse LLM response as JSON:\n{raw[:500]}")
