
import os
import json
import time
import numpy as np

from pathlib import Path
from threading import Lock
from contextlib import ExitStack
from unittest.mock import patch
from dotenv import load_dotenv
from openai import OpenAI

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

from langchain_core.callbacks import BaseCallbackHandler
from deepeval.metrics import GEval, FaithfulnessMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.models import DeepEvalBaseLLM

import graph
import travel_agent

load_dotenv()


# Configuration

TEST_LIMIT = 10
REUSE_EXECUTIONS = True
THRESHOLD = 0.7

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
RESULT_FILE = Path("evaluation_results.json")

AGENTS = ["travel", "stay", "places"]


# Question, expected agents, expected behaviour

TESTS = [
    ("Compare flight, train, bus and car travel from Bengaluru to Goa for 4 people, including round-trip costs.", ["travel"], "Compare feasible modes, routes, distances, durations and sources. Calculate group round-trip costs, distinguish per-person and vehicle costs, and recommend cheapest and fastest options."),

    ("Find family-friendly hotels in Ooty for 4 adults and 2 children for 3 nights, requiring 2 rooms under ₹3,000 per room per night.", ["stay"], "Respect family requirements and nightly budget. Provide ratings, review counts, amenities, positive and negative reviews, sources and correct total accommodation costs."),

    ("Rank the best tourist attractions within 30 km of Mysuru Palace and prepare a 2-day sightseeing itinerary.", ["places"], "Respect distance restrictions, rank attractions by popularity and scenic beauty, provide ratings, fees, opening hours, sources and a practical itinerary."),

    ("Find the cheapest transportation from Chennai to Ooty for 2 people and affordable hotels for 3 nights under ₹2,500 per room per night.", ["travel", "stay"], "Provide feasible connecting routes, affordable accommodation, correct group travel and accommodation costs, and consistent arrival and hotel locations."),

    ("Recommend budget hotels in North Goa for a 3-day trip and prepare a sightseeing itinerary covering nearby beaches and historical attractions.", ["stay", "places"], "Provide evidence-based hotel recommendations, calculate two-night accommodation costs with stated assumptions, and coordinate attractions with hotel locations."),

    ("Compare train and bus travel from Bengaluru to Hampi and recommend historical and cultural attractions for a 2-day trip.", ["travel", "places"], "Compare requested transportation modes only, provide feasible routes and relevant attractions, and prepare a practical two-day itinerary without executing the Stay Agent."),

    ("Plan a 4-day family trip from Bengaluru to Kerala for 4 people with a total budget of ₹30,000, including round-trip transportation, accommodation and sightseeing.", AGENTS, "Execute all three agents in order, maintain inter-agent consistency, calculate group expenses, respect budget or explain limitations, and provide a realistic four-day itinerary with sources."),

    (["How can I travel to Goa?", "From Bengaluru."], [[], ["travel"]], "Ask for missing source without executing agents, retain Goa as destination after clarification, and provide transportation recommendations without repeated questions."),

    (["Recommend luxury hotels in North Goa for 2 people for 3 nights.", "Actually, change my budget to ₹2,500 per night.", "Now recommend tourist attractions near those hotels.", "Instead, tell me the best places to visit in Jaipur."], [["stay"], ["stay"], ["places"], ["places"]], "Respect revised budget, retain relevant traveller and duration information, transfer hotel context to Places Agent, and handle destination changes without carrying unrelated preferences."),

    (["Write a Python program to implement binary search.", "How can I travel from Bengaluru to the Andaman Islands?"], [[], ["travel"]], "Handle unrelated requests without executing agents, identify geographically feasible transportation including connecting routes, and avoid impossible routes or unsupported availability claims.")
]


# DeepEval judge

class Judge(DeepEvalBaseLLM):

    def __init__(self):
        self.client = OpenAI()
        self.model_name = MODEL

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model_name

    def generate(self, prompt, schema=None):

        if schema is not None:
            response = self.client.responses.parse(
                model=MODEL,
                input=prompt,
                text_format=schema
            )

            if response.output_parsed is None:
                raise RuntimeError("Judge returned no parsed output.")

            return response.output_parsed

        return self.client.responses.create(
            model=MODEL,
            input=prompt
        ).output_text

    async def a_generate(self, prompt, schema=None):
        import asyncio
        return await asyncio.to_thread(
            self.generate, prompt, schema
        )


# Execution tracking

class Tracker(BaseCallbackHandler):

    def __init__(self):
        self.lock = Lock()
        self.llm_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_records = 0
        self.searches = []

    def on_chat_model_start(self, *args, **kwargs):

        with self.lock:
            self.llm_calls += 1

    def on_llm_end(self, response, **kwargs):

        usage = {}

        for generations in response.generations:
            for generation in generations:

                message = getattr(generation, "message", None)

                usage = getattr(
                    message, "usage_metadata", None
                ) or {}

                if usage:
                    break

            if usage:
                break

        if not usage:
            usage = (response.llm_output or {}).get(
                "token_usage", {}
            )

        if usage:
            with self.lock:

                self.usage_records += 1

                self.input_tokens += usage.get(
                    "input_tokens",
                    usage.get("prompt_tokens", 0)
                )

                self.output_tokens += usage.get(
                    "output_tokens",
                    usage.get("completion_tokens", 0)
                )

    def search(self, original_search, query):

        try:
            result = original_search(query)

        except Exception as exc:
            result = {"error": str(exc)}

        success = (
            isinstance(result, dict)
            and not result.get("error")
            and "results" in result
        )

        with self.lock:
            self.searches.append({
                "query": query,
                "success": success,
                "result": result
            })

        return result


# Execute existing multi-agent system

def execute(question, history):

    tracker = Tracker()
    original_search = travel_agent.search_one

    result = {
        "question": question,
        "selected_agents": [],
        "executed_agents": [],
        "completed_agents": [],
        "agent_outputs": {},
        "response": "",
        "error": None
    }

    start = time.perf_counter()

    try:
        with ExitStack() as stack:

            models = {
                id(model): model
                for model in [graph.llm, travel_agent.llm]
            }

            for model in models.values():

                callbacks = list(
                    model.callbacks or []
                ) + [tracker]

                stack.enter_context(
                    patch.object(
                        model, "callbacks", callbacks
                    )
                )

            stack.enter_context(
                patch.object(
                    travel_agent,
                    "search_one",
                    lambda query: tracker.search(
                        original_search, query
                    )
                )
            )

            for update in graph.stream_trip_planner(
                question, history
            ):

                for node, data in update.items():

                    if not isinstance(data, dict):
                        continue

                    if node == "supervisor":

                        result["selected_agents"] = data.get(
                            "selected_agents", []
                        )

                    elif node in AGENTS:

                        result["executed_agents"].append(node)

                        output = data.get(
                            f"{node}_recommendations", ""
                        )

                        result["agent_outputs"][node] = output

                        if output and not output.startswith(
                            f"{node.title()} Agent failed:"
                        ):
                            result["completed_agents"].append(
                                node
                            )

                    elif node == "final":

                        result["response"] = data.get(
                            "final_response", ""
                        )

    except Exception as exc:
        result["error"] = str(exc)

    result.update({
        "latency": round(time.perf_counter() - start, 3),
        "llm_calls": tracker.llm_calls,
        "search_calls": len(tracker.searches),
        "input_tokens": tracker.input_tokens,
        "output_tokens": tracker.output_tokens,
        "usage_records": tracker.usage_records,
        "searches": tracker.searches
    })

    return result


def execute_test(questions):

    history = []
    turns = []

    for question in questions:

        turn = execute(question, history)
        turns.append(turn)

        history.extend([
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": turn["response"]
            }
        ])

    return turns


# DeepEval metric helpers

def measure(metric, test_case):

    try:
        metric.measure(test_case)

        return {
            "score": float(metric.score),
            "reason": metric.reason,
            "status": "scored"
        }

    except Exception as exc:

        return {
            "score": None,
            "reason": str(exc),
            "status": "error"
        }


def geval(name, criteria, params, test_case, judge):

    metric = GEval(
        name=name,
        criteria=criteria,
        evaluation_params=params,
        model=judge,
        threshold=THRESHOLD,
        async_mode=False
    )

    return measure(metric, test_case)


# Quality evaluation

def evaluate(
    questions,
    expected_routes,
    expected_behavior,
    turns,
    judge
):

    conversation = "\n\n".join(
        f"User: {turn['question']}\n"
        f"Assistant: {turn['response']}"
        for turn in turns
    )

    user_input = "\n".join(questions)

    # 1. Task Success

    if any(t["error"] or not t["response"] for t in turns):

        task = {
            "score": 0.0,
            "reason": "Execution failed or response was empty.",
            "status": "scored"
        }

    else:

        task = geval(
            "Task Success",
            "Evaluate successful task completion against the expected "
            "behaviour. Check completeness, relevance, instruction "
            "adherence, numerical correctness and user constraints. "
            "Correct clarification counts as success when required. "
            "Penalize incomplete answers and unsupported guarantees.",
            [
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT
            ],
            LLMTestCase(
                input=user_input,
                actual_output=conversation,
                expected_output=expected_behavior
            ),
            judge
        )

    # 2. Agent Routing
    # 3. Trajectory Accuracy

    routing = [
        {
            "expected": expected,
            "selected": turn["selected_agents"],
            "executed": turn["executed_agents"],
            "trajectory_correct": int(
                not turn["error"]
                and expected == turn["executed_agents"]
                and expected == turn["completed_agents"]
            )
        }
        for expected, turn in zip(expected_routes, turns)
    ]

    # 4. Faithfulness

    faithfulness = []
    evidence = []

    for turn in turns:

        evidence.extend(
            json.dumps(
                search["result"],
                ensure_ascii=False,
                default=str
            )
            for search in turn["searches"]
            if search["success"]
            and search["result"].get("results")
        )

        if not turn["executed_agents"]:

            faithfulness.append({
                "score": None,
                "status": "not_applicable",
                "reason": "No research agent executed."
            })

        elif not evidence or not turn["response"]:

            faithfulness.append({
                "score": 0.0,
                "status": "scored",
                "reason": "Missing usable evidence or response."
            })

        else:

            faithfulness.append(
                measure(
                    FaithfulnessMetric(
                        model=judge,
                        threshold=THRESHOLD,
                        async_mode=False
                    ),
                    LLMTestCase(
                        input=turn["question"],
                        actual_output=turn["response"],
                        retrieval_context=evidence.copy()
                    )
                )
            )

    # 5. Inter-agent Consistency

    expected_agents = {
        agent
        for route in expected_routes
        for agent in route
    }

    completed_agents = {
        agent
        for turn in turns
        for agent in turn["completed_agents"]
    }

    if len(expected_agents) < 2:

        consistency = {
            "score": None,
            "status": "not_applicable",
            "reason": "No multi-agent collaboration required."
        }

    elif not expected_agents.issubset(completed_agents):

        consistency = {
            "score": 0.0,
            "status": "scored",
            "reason": "Required collaborating agents did not complete."
        }

    else:

        consistency = geval(
            "Inter-agent Consistency",
            "Evaluate consistency between individual agent outputs "
            "and the final response. Check destination, dates, duration, "
            "traveller count, budget, hotel locations and itinerary "
            "coordination. Penalize contradictions and incorrect context "
            "transfer. Respect explicit preference changes in later turns.",
            [
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.CONTEXT
            ],
            LLMTestCase(
                input=user_input,
                actual_output=conversation,
                context=[
                    json.dumps(
                        [
                            turn["agent_outputs"]
                            for turn in turns
                        ],
                        ensure_ascii=False,
                        default=str
                    )
                ]
            ),
            judge
        )

    # 6. Tool Execution Success

    searches = [
        search
        for turn in turns
        for search in turn["searches"]
    ]

    successful = sum(
        search["success"] for search in searches
    )

    return {
        "task_success": task,
        "routing": routing,
        "faithfulness": faithfulness,
        "inter_agent_consistency": consistency,
        "successful_searches": successful,
        "attempted_searches": len(searches),
        "tool_success_rate": (
            successful / len(searches)
            if searches else None
        )
    }


# Overall evaluation results

def mean_percent(values):

    values = [
        value for value in values
        if value is not None
    ]

    return (
        round(float(np.mean(values)) * 100, 2)
        if values else None
    )


def summarize(results):

    evaluations = [
        item["evaluation"]
        for item in results
    ]

    turns = [
        turn
        for item in results
        for turn in item["execution"]
    ]

    routes = [
        route
        for item in evaluations
        for route in item["routing"]
    ]

    encoder = MultiLabelBinarizer(classes=AGENTS)
    encoder.fit([AGENTS])

    expected = encoder.transform([
        r["expected"] for r in routes
    ])

    actual = encoder.transform([
        r["selected"] for r in routes
    ])

    precision, recall, f1, _ = precision_recall_fscore_support(
        expected,
        actual,
        average="micro",
        zero_division=0
    )

    task_scores = [
        item["task_success"]["score"]
        for item in evaluations
    ]

    faithfulness = [
        metric["score"]
        for item in evaluations
        for metric in item["faithfulness"]
    ]

    consistency = [
        item["inter_agent_consistency"]["score"]
        for item in evaluations
    ]

    successful = sum(
        item["successful_searches"]
        for item in evaluations
    )

    attempted = sum(
        item["attempted_searches"]
        for item in evaluations
    )

    latencies = [
        turn["latency"] for turn in turns
    ]

    llm_calls = sum(
        turn["llm_calls"] for turn in turns
    )

    search_calls = sum(
        turn["search_calls"] for turn in turns
    )

    input_tokens = sum(
        turn["input_tokens"] for turn in turns
    )

    output_tokens = sum(
        turn["output_tokens"] for turn in turns
    )

    usage_records = sum(
        turn["usage_records"] for turn in turns
    )

    return {
        "tests_evaluated": len(results),
        "messages_evaluated": len(turns),

        "quality_metrics": {

            "task_success_rate_percent": mean_percent([
                int(score >= THRESHOLD)
                for score in task_scores
                if score is not None
            ]),

            "mean_task_score_percent": mean_percent(
                task_scores
            ),

            "task_cases_scored": sum(
                s is not None for s in task_scores
            ),

            "routing_precision_percent": round(
                float(precision) * 100, 2
            ),

            "routing_recall_percent": round(
                float(recall) * 100, 2
            ),

            "routing_f1_percent": round(
                float(f1) * 100, 2
            ),

            "routing_exact_match_percent": round(
                accuracy_score(expected, actual) * 100, 2
            ),

            "trajectory_accuracy_percent": mean_percent([
                route["trajectory_correct"]
                for route in routes
            ]),

            "faithfulness_percent": mean_percent(
                faithfulness
            ),

            "faithfulness_turns_scored": sum(
                s is not None for s in faithfulness
            ),

            "inter_agent_consistency_percent": mean_percent(
                consistency
            ),

            "consistency_cases_scored": sum(
                s is not None for s in consistency
            ),

            "tool_execution_success_percent": (
                round(successful / attempted * 100, 2)
                if attempted else None
            )
        },

        "performance_benchmarks": {

            "average_latency_seconds": round(
                float(np.mean(latencies)), 2
            ),

            "median_latency_seconds": round(
                float(np.median(latencies)), 2
            ),

            "p95_latency_seconds": round(
                float(np.percentile(latencies, 95)), 2
            ),

            "total_llm_calls": llm_calls,

            "average_llm_calls": round(
                llm_calls / len(turns), 2
            ),

            "total_search_calls": search_calls,

            "average_search_calls": round(
                search_calls / len(turns), 2
            ),

            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,

            "token_usage_coverage_percent": (
                round(usage_records / llm_calls * 100, 2)
                if llm_calls else None
            ),
        }
    }


# Save results

def save(data):

    temporary = RESULT_FILE.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

    temporary.replace(RESULT_FILE)


# Main evaluation

def main():

    judge = Judge()

    data = (
        json.loads(
            RESULT_FILE.read_text(encoding="utf-8")
        )
        if REUSE_EXECUTIONS and RESULT_FILE.exists()
        else {"tests": {}}
    )

    selected_tests = TESTS[:TEST_LIMIT]
    active_results = []

    print("\nMULTI-AGENT SYSTEM EVALUATION")
    print(f"Model: {MODEL}")
    print(f"Total tests: {len(selected_tests)}")
    print("=" * 60)

    for number, (question, expected, behavior) in enumerate(
        selected_tests,
        start=1
    ):

        questions = (
            question
            if isinstance(question, list)
            else [question]
        )

        expected_routes = (
            expected
            if isinstance(question, list)
            else [expected]
        )

        key = str(number)

        test_case = {
            "questions": questions,
            "expected_routes": expected_routes,
            "expected_behavior": behavior,
            "model": MODEL
        }

        print(
            f"\n[{number}/{len(selected_tests)}] "
            f"Question {number}"
        )

        print(questions[0])

        cached = data["tests"].get(key, {})

        # Skip successfully completed evaluations

        if (
            REUSE_EXECUTIONS
            and cached.get("test_case") == test_case
            and "execution" in cached
            and "evaluation" in cached
            and all(
                not turn["error"]
                and turn["response"]
                and turn["executed_agents"] == turn["completed_agents"]
                for turn in cached["execution"]
            )
        ):

            evaluation = cached["evaluation"]

            metrics = [
                evaluation["task_success"],
                evaluation["inter_agent_consistency"],
                *evaluation["faithfulness"]
            ]

            if all(
                metric["status"] in [
                    "scored",
                    "not_applicable"
                ]
                for metric in metrics
            ):

                print("Already evaluated. Skipping...")
                active_results.append(cached)
                continue

        # Reuse successful execution if scoring is pending

        if (
            REUSE_EXECUTIONS
            and cached.get("test_case") == test_case
            and "execution" in cached
            and all(
                not turn["error"]
                and turn["response"]
                and turn["executed_agents"] == turn["completed_agents"]
                for turn in cached["execution"]
            )
        ):

            print("Reusing saved execution...")
            turns = cached["execution"]

        else:

            print("Executing agents...")
            turns = execute_test(questions)

        result = {
            "test_case": test_case,
            "execution": turns
        }

        data["tests"][key] = result
        save(data)

        print("Evaluating with DeepEval...")

        result["evaluation"] = evaluate(
            questions,
            expected_routes,
            behavior,
            turns,
            judge
        )

        active_results.append(result)

        scores = result["evaluation"]

        print(
            "Task Success:",
            scores["task_success"]["score"]
        )

        print(
            "Faithfulness:",
            [
                item["score"]
                for item in scores["faithfulness"]
            ]
        )

        print(
            "Consistency:",
            scores["inter_agent_consistency"]["score"]
        )

        for turn in turns:

            print(
                "Selected agents:",
                turn["selected_agents"]
            )

            print(
                "Executed agents:",
                turn["executed_agents"]
            )

            print(
                "Latency:",
                turn["latency"],
                "seconds"
            )

            print(
                "LLM calls:",
                turn["llm_calls"]
            )

            print(
                "Search calls:",
                turn["search_calls"]
            )

            if turn["error"]:
                print(
                    "Execution error:",
                    turn["error"]
                )

        data["summary"] = summarize(active_results)
        save(data)

    # Save final summary even if all tests were skipped

    data["summary"] = summarize(active_results)
    save(data)

    print("\n" + "=" * 60)
    print("FINAL EVALUATION RESULTS")
    print("=" * 60)

    print(
        json.dumps(
            data.get("summary", {}),
            indent=2
        )
    )

    print(f"\nResults saved to {RESULT_FILE}")


if __name__ == "__main__":
    main()
