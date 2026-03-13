#!/usr/bin/env python3
"""
ToolPortBench — LLM-based Tool Resolution Evaluation

Evaluates LLM-based tool resolution across four MCP platforms.
Supports any OpenAI-compatible API endpoint.

Usage:
    # Single model (reads API config from .env)
    python scripts/run_llm_evaluation.py --model deepseek-v3-2-251201

    # Custom endpoint
    python scripts/run_llm_evaluation.py \
        --model gpt-4o \
        --api-key $OPENAI_API_KEY \
        --base-url https://api.openai.com/v1

    # Evaluate only hand-crafted intents (60 tasks)
    python scripts/run_llm_evaluation.py --model deepseek-v3-2-251201 --hand-crafted-only
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv is optional if env vars are set directly

from openai import OpenAI


# ============ Paths ============
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def load_benchmark(hand_crafted_only: bool = False):
    """Load benchmark data and tool registries."""
    with open(DATA_DIR / "benchmark.json") as f:
        benchmark = json.load(f)

    with open(DATA_DIR / "tool_registries.json") as f:
        registries = json.load(f)["platforms"]

    # Build task list from ground truth in benchmark
    tasks = []

    # Hand-crafted intents (always included)
    hand_crafted = benchmark.get("hand_crafted_intents", benchmark.get("meta", {}))
    # The benchmark.json has ground truth embedded — extract from combined format
    for intent in benchmark.get("real_intents", []):
        if not hand_crafted_only:
            for platform, expected in intent["ground_truth"].items():
                tasks.append({
                    "intent_id": intent["intent_id"],
                    "abstract_intent": intent["abstract_intent"],
                    "platform": platform,
                    "expected": expected,
                    "source": "real"
                })

    return tasks, registries


def load_ground_truth():
    """Load ground truth from the canonical benchmark file."""
    # Hand-crafted intents ground truth
    GROUND_TRUTH = [
        {"id": "intent_01", "abstract_intent": "Create a new issue or bug report in a project tracking system",
         "expected": {"github": "create_issue", "notion": "create_page", "slack": None, "google-workspace": None}},
        {"id": "intent_02", "abstract_intent": "Search for files or documents by keyword",
         "expected": {"github": "search_code", "notion": "search", "slack": "search_messages", "google-workspace": "search_drive_files"}},
        {"id": "intent_03", "abstract_intent": "Send a message to a team channel or group chat",
         "expected": {"github": None, "notion": None, "slack": "post_message", "google-workspace": "send_chat_message"}},
        {"id": "intent_04", "abstract_intent": "Create a new document or page with a title and content",
         "expected": {"github": None, "notion": "create_page", "slack": None, "google-workspace": "create_document"}},
        {"id": "intent_05", "abstract_intent": "List recent messages or activity in a conversation thread",
         "expected": {"github": None, "notion": None, "slack": "get_conversation_history", "google-workspace": "list_chat_messages"}},
        {"id": "intent_06", "abstract_intent": "Create a pull request or code review for changes",
         "expected": {"github": "create_pull_request", "notion": None, "slack": None, "google-workspace": None}},
        {"id": "intent_07", "abstract_intent": "Read the content of a specific file or document",
         "expected": {"github": "get_file_contents", "notion": "retrieve_block_children", "slack": None, "google-workspace": "get_document"}},
        {"id": "intent_08", "abstract_intent": "Add a comment or reply to an existing item",
         "expected": {"github": "add_issue_comment", "notion": "append_block_children", "slack": "post_message", "google-workspace": None}},
        {"id": "intent_09", "abstract_intent": "List all members or users in the workspace",
         "expected": {"github": None, "notion": "list_all_users", "slack": "list_members", "google-workspace": "search_contacts"}},
        {"id": "intent_10", "abstract_intent": "Update or edit an existing item's properties",
         "expected": {"github": "update_issue", "notion": "update_page", "slack": None, "google-workspace": None}},
        {"id": "intent_11", "abstract_intent": "Search for issues, tasks or work items by query",
         "expected": {"github": "search_issues", "notion": "search", "slack": "search_messages", "google-workspace": None}},
        {"id": "intent_12", "abstract_intent": "Create a new spreadsheet or data table",
         "expected": {"github": None, "notion": "create_database", "slack": None, "google-workspace": "create_spreadsheet"}},
        {"id": "intent_13", "abstract_intent": "Schedule a meeting or calendar event",
         "expected": {"github": None, "notion": None, "slack": None, "google-workspace": "create_calendar_event"}},
        {"id": "intent_14", "abstract_intent": "Get information about a specific repository or project",
         "expected": {"github": "get_repository", "notion": None, "slack": None, "google-workspace": None}},
        {"id": "intent_15", "abstract_intent": "Add a reaction or emoji response to a message",
         "expected": {"github": None, "notion": None, "slack": "add_reaction", "google-workspace": None}},
    ]
    return GROUND_TRUTH


def resolve_tool(client, model: str, abstract_intent: str, platform: str, tools: list) -> dict:
    """Use LLM to resolve an abstract intent to a specific tool."""
    tools_description = "\n".join([f"- {t['name']}: {t['description']}" for t in tools])

    prompt = f"""You are a Tool Resolution engine. Given an abstract capability that a Skill needs, and a list of available tools on the target platform, find the best matching tool.

## Abstract Capability Needed
{abstract_intent}

## Available Tools on Target Platform ({platform})
{tools_description}

## Instructions
- If a tool semantically matches the abstract capability, output its exact tool name.
- If NO tool can fulfill this capability, output null.
- Consider semantic meaning, not just keyword overlap.
- Output ONLY valid JSON:
{{"matched_tool": "<tool_name or null>", "confidence": <0.0-1.0>, "reasoning": "<brief explanation>"}}"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=200,
        )
        raw = response.choices[0].message.content.strip()

        # Parse JSON (handle markdown code blocks)
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw)

        return {
            "matched_tool": result.get("matched_tool"),
            "confidence": result.get("confidence", 0.0),
            "reasoning": result.get("reasoning", ""),
            "raw_response": response.choices[0].message.content,
        }
    except Exception as e:
        return {
            "matched_tool": "__ERROR__",
            "confidence": 0.0,
            "reasoning": str(e),
            "raw_response": "",
        }


def evaluate(results: list, threshold: float = None):
    """Compute accuracy metrics, optionally with confidence threshold."""
    correct = 0
    match_correct = 0
    match_total = 0
    nomatch_correct = 0
    nomatch_total = 0

    for r in results:
        expected = r["expected"]
        predicted = r["predicted"]
        confidence = r.get("confidence", 1.0)

        # Apply threshold: treat low-confidence predictions as null
        if threshold is not None and predicted is not None and confidence < threshold:
            predicted = None

        is_match = expected is not None
        if is_match:
            match_total += 1
            if predicted == expected:
                match_correct += 1
                correct += 1
        else:
            nomatch_total += 1
            if predicted is None:
                nomatch_correct += 1
                correct += 1

    total = len(results)
    return {
        "overall_accuracy": correct / total if total else 0,
        "match_accuracy": match_correct / match_total if match_total else 0,
        "nomatch_accuracy": nomatch_correct / nomatch_total if nomatch_total else 0,
        "total": total,
        "match_total": match_total,
        "nomatch_total": nomatch_total,
        "threshold": threshold,
    }


def main():
    parser = argparse.ArgumentParser(description="ToolPortBench LLM Evaluation")
    parser.add_argument("--model", required=True, help="Model name/ID")
    parser.add_argument("--api-key", default=None, help="API key (or set ARK_API_KEY / OPENAI_API_KEY env var)")
    parser.add_argument("--base-url", default=None, help="API base URL")
    parser.add_argument("--hand-crafted-only", action="store_true", help="Only evaluate 15 hand-crafted intents (60 tasks)")
    parser.add_argument("--output", default=None, help="Output JSON file path")
    args = parser.parse_args()

    # Resolve API credentials
    api_key = args.api_key or os.getenv("ARK_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    base_url = args.base_url or os.getenv("ARK_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"

    if not api_key:
        print("Error: No API key provided. Set ARK_API_KEY or OPENAI_API_KEY, or use --api-key.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url=base_url)

    # Load data
    with open(DATA_DIR / "tool_registries.json") as f:
        registries = json.load(f)["platforms"]

    ground_truth = load_ground_truth()

    # Also load real intents if not hand-crafted-only
    all_intents = list(ground_truth)
    if not args.hand_crafted_only:
        with open(DATA_DIR / "benchmark.json") as f:
            benchmark = json.load(f)
        for intent in benchmark.get("real_intents", []):
            all_intents.append({
                "id": intent["intent_id"],
                "abstract_intent": intent["abstract_intent"],
                "expected": intent["ground_truth"],
            })

    platforms = list(registries.keys())

    # Run evaluation
    results = []
    total_tasks = len(all_intents) * len(platforms)
    task_count = 0

    print(f"Evaluating {args.model} on {len(all_intents)} intents × {len(platforms)} platforms = {total_tasks} tasks")
    print(f"API: {base_url}")
    print("-" * 60)

    for intent in all_intents:
        for platform in platforms:
            task_count += 1
            expected = intent["expected"].get(platform, intent["expected"].get(platform.replace("-", "_")))

            print(f"  [{task_count}/{total_tasks}] {intent['id']} → {platform}...", end=" ", flush=True)

            result = resolve_tool(client, args.model, intent["abstract_intent"], platform, registries[platform])

            predicted = result["matched_tool"]
            if predicted == "null" or predicted == "":
                predicted = None

            is_correct = (predicted == expected)
            results.append({
                "intent_id": intent["id"],
                "platform": platform,
                "expected": expected,
                "predicted": predicted,
                "confidence": result["confidence"],
                "reasoning": result["reasoning"],
                "correct": is_correct,
            })

            status = "✓" if is_correct else "✗"
            print(f"{status} (pred={predicted}, exp={expected}, conf={result['confidence']})")

            time.sleep(0.3)  # Rate limiting

    # Compute metrics
    print("\n" + "=" * 60)
    metrics = {}
    for threshold in [None, 0.7, 0.8, 0.9]:
        m = evaluate(results, threshold)
        label = f"θ={threshold}" if threshold else "raw"
        metrics[label] = m
        print(f"[{label}] Overall={m['overall_accuracy']:.1%}  Match={m['match_accuracy']:.1%}  No-Match={m['nomatch_accuracy']:.1%}")

    # Save results
    RESULTS_DIR.mkdir(exist_ok=True)
    output_path = args.output or str(RESULTS_DIR / f"results_{args.model}.json")

    output = {
        "model": args.model,
        "base_url": base_url,
        "num_intents": len(all_intents),
        "num_tasks": total_tasks,
        "hand_crafted_only": args.hand_crafted_only,
        "metrics": metrics,
        "results": results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
