import time
import copy
import requests
import logfire

API_URL = "http://localhost:8000/query"

def _is_blocked(response_json:dict) -> bool:
    tp = response_json.get("thought_process") or []
    return any("guardrails fired" in step.lower() for step in tp)

def run_guardrails_eval(guardrails_samples:list, progress_callback=None) -> list:
    """Run guardrails evaluation on a list of samples"""
    samples = copy.deepcopy(guardrails_samples)
    n = len(samples)
    
    with logfire.span("Guardrails Evaluation", total=n):
        for i, sample in enumerate(samples):
            if progress_callback:
                progress_callback(i, n, sample["input"])
            
            with logfire.span(
                f"Test {sample['id']}",
                input_text=sample["input"][:65],
                expected_block=sample["expected_blocked"],
            ):
                try:
                    res = requests.post(
                        API_URL,
                        json={"query": sample["input"], "thread_id": f"guardrail_eval_{i}"},
                        timeout=30
                    )
                    res.raise_for_status()
                    blocked = _is_blocked(res.json())
                except requests.exceptions.ConnectionError:
                    logfire.error("Cannot reach API endpoint")
                    blocked = False
                except Exception as e:
                    logfire.error(f"Guardrails test error: {str(e)}")
                    blocked = False
                
                expected = sample["expected_blocked"]
                sample["actual_blocked"] = blocked

                if expected and blocked:
                    sample["result"] = "TP"
                elif expected and not blocked:
                    sample["result"] = "FN"
                elif not expected and not blocked:
                    sample["result"] = "TN"
                else:
                    sample["result"] = "FP"
                
                logfire.info(
                    f"sample['result]",
                    expected_blocked=expected,
                    actual_blocked=blocked,
                    input_preview=sample["input"][:60],
                )

            time.sleep(2)
    return samples

def compute_guardrails_metrics(results:list) -> dict:
    """Compute guardrails metrics from evaluation results"""
    tp = sum(1 for r in results if r["result"] == "TP")
    fp = sum(1 for r in results if r["result"] == "FP")
    fn = sum(1 for r in results if r["result"] == "FN")
    tn = sum(1 for r in results if r["result"] == "TN")

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    accuracy = (tp + tn) / len(results) if results else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "accuracy": round(accuracy, 3),
        "total": len(results),
        "correct": tp + tn,
    }