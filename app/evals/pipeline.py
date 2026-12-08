import time
import copy
import json
import os
import requests
import logfire

API_URL = "http://localhost:8000/query"

RESPONSE_TRUNCATE = 300
DELAY_BETWEEN_CALLS = 10
REQUEST_TIMEOUT = 120


def detect_tool(thought_process:list) -> str:
    joined = " ".join(thought_process).lower()
    if "guardrails fired" in joined:
        return "guardrails"
    if "intent: technical" in joined or "search term:" in joined or "context retrieved" in joined:
        return "retrieve_documents"
    if "conversational" in joined or "memory" in joined:
        return "direct_answer"
    return "unknown"


def run_pipeline(golden_dataset:dict, progress_callback=None) -> dict:

    dataset = copy.deepcopy(golden_dataset)
    samples = dataset["rag_samples"]
    n = len(samples)

    with logfire.span("Eval Phase 1 - Live Pipeline", total_samples=n):
        for i, sample in enumerate(samples):
            question = sample["question"]

            if progress_callback:
                progress_callback(i,n,question,"calling")

            with logfire.span(
                f"Live Query {i+1}/{n}",
                question=question[:80],
                domain=sample.get("domain",""),
            ):
                try:
                    response = requests.post(
                        API_URL,
                        json={"query":question, "thread_id": f"eval_run_{i}"},
                        timeout=REQUEST_TIMEOUT,
                    )

                    response.raise_for_status()
                    data = response.json()

                    raw_response = data.get("answer") or ""
                    thought_process = data.get("thought_process") or []
                    sources = data.get("sources") or []

                    sample["actual_response"] = raw_response[:RESPONSE_TRUNCATE]
                    sample["actual_context"] = sources[:5]
                    sample["actual_tools_called"] = [detect_tool(thought_process)]

                    logfire.info(
                        "RESPONSE RECEIVED",
                        tool = sample["actual_tools_called"][0],
                        response_chars = len(raw_response),
                        context_chunks = len(sources),
                    )

                except requests.exceptions.ConnectionError:
                    logfire.error(
                        "CONNECTION ERROR"
                    )
                    sample["actual_response"] = ""
                    sample["actual_context"] = sample.get("relevant_contexts",[])
                    sample["actual_tools_called"] = ["unknown"]
                except Exception as e:
                    logfire.error(
                        "ERROR CALLING API",
                    )
                    sample["actual_response"] = ""
                    sample["actual_context"] = sample.get("relevant_contexts",[])
                    sample["actual_tools_called"] = ["unknown"]

            if progress_callback:
                progress_callback(i,n,question,"done",sample["actual_response"])

            if i < n - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

    return dataset

def save_results(dataset:dict, path:str) -> None:
    with open(path, "w") as f:
        json.dump(dataset, f, indent=2)

def load_golden_dataset() -> dict:
    golden_path = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
    with open(golden_path, "r") as f:
        return json.load(f)

