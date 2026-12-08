import os
import asyncio
import instructor
import logfire
import pandas as pd
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness
)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
JUDGE_MODEL = "openai/gpt-oss-20b"
COOLDOWN_STANDARD = 62
COOLDOWN_MINI = 40
GENERAL_BATCH_SIZE = 1

CONTEXT_TRUNCATE = 300
CONTEXT_LIMIT = 2

def _build_judge():
    api_key = os.getenv("JUDGE_GROQ") or os.getenv("GROQ_API_KEY")
    client = AsyncOpenAI(base_url=GROQ_BASE_URL, api_key=api_key)
    # gpt-oss is a reasoning model; Mode.JSON fails Groq schema validation.
    # JSON_O1 tolerates reasoning traces before the structured payload.
    llm = llm_factory(
        JUDGE_MODEL,
        provider="openai",
        client=client,
        mode=instructor.Mode.JSON_O1,
        temperature=0,
        # Default 1024 is too low once gpt-oss spends tokens on reasoning.
        max_tokens=8192,
        reasoning_effort="low",
    )
    embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        use_api=False
    )
    return llm, embeddings

async def _cooldown(seconds:int, label:str, status_cb=None):
    msg = f"{seconds}s cooldown after {label}"
    if status_cb:
        status_cb(msg)
    for _ in range(seconds // 10):
        await asyncio.sleep(10)
    if status_cb:
        status_cb(f"READY - next experiment")

def _prep_samples(golden_dataset:dict) -> list:

    valid = []
    for s in golden_dataset["rag_samples"]:
        response = s.get("actual_response","").strip()
        if not response:
            continue
        raw_contexts = s.get("actual_contexts") or s.get("relevant_contexts") or []
        contexts = [c[:CONTEXT_TRUNCATE] for c in raw_contexts[:CONTEXT_LIMIT]]
        valid.append({**s, "actual_contexts":contexts})
    return valid

def _score_df(metric_key:str, samples:list, scores) -> pd.DataFrame:
    return pd.DataFrame([
        {"question":s["question"][:65], metric_key: round(float(r.value), 3)}
        for s, r in zip(samples, scores)
    ])

async def _batched_score(metric, inputs: list, samples: list, status_cb=None, label: str = "") -> list:
    
    all_scores = []
    batches = [inputs[i:i+GENERAL_BATCH_SIZE] for i in range(0, len(inputs), GENERAL_BATCH_SIZE)]
    for b_idx, batch in enumerate(batches):
        if b_idx > 0:
            await _cooldown(COOLDOWN_MINI, f"{label} - batch {b_idx}", status_cb)
        scores = await metric.abatch_score(batch)
        all_scores.extend(scores)
    return all_scores


async def run_all_metrics(golden_dataset:dict, status_cb=None) -> dict:
    """Run all metrics on a golden dataset"""

    judge_llm, ragas_embeddings = _build_judge()
    samples = _prep_samples(golden_dataset)

    if not samples:
        raise ValueError("No samples found with actual response.")

    results = {}

    with logfire.span(f"Phase 2 : run_all_metrics for {len(samples)} samples"):

        # 1. Faithfulness
        if status_cb:
            status_cb("1/6 Running Faithfulness metric...")
        with logfire.span("Faithfulness"):
            inputs = [
                {
                    "user_input": s["question"],
                    "response": s["actual_response"],
                    "retrieved_contexts": s["actual_contexts"],
                }
                for s in samples
            ]
            scores = await _batched_score(Faithfulness(llm=judge_llm), inputs, samples, status_cb, "Faithfulness")
            df = _score_df("faithfulness", samples, scores)
            results["faithfulness"] = df
            logfire.info("Faithfulness results DONE", avg=round(df["faithfulness"].mean(), 3))

        await _cooldown(COOLDOWN_STANDARD, "Faithfulness", status_cb)

        # 2. Answer Relevancy
        if status_cb:
            status_cb("2/6 Running Answer Relevancy metric...")
        with logfire.span("Answer Relevancy"):
            inputs = [
                {
                    "user_input": s["question"],
                    "response": s["actual_response"],
                }
                for s in samples
            ]
            scores = await _batched_score(
                AnswerRelevancy(llm=judge_llm, embeddings=ragas_embeddings),
                inputs,
                samples,
                status_cb,
                "Answer Relevancy",
            )
            df = _score_df("answer_relevancy", samples, scores)
            results["answer_relevancy"] = df
            logfire.info("Answer Relevancy results DONE", avg=round(df["answer_relevancy"].mean(), 3))

        await _cooldown(COOLDOWN_STANDARD, "Answer Relevancy", status_cb)

        # 3. Context Precision
        if status_cb:
            status_cb("3/6 Running Context Precision metric...")
        with logfire.span("Exp-3 :Context Precision"):
            inputs = [
                {
                    "user_input": s["question"],
                    "reference": s["reference"],
                    "retrieved_contexts": s["actual_contexts"],
                }
                for s in samples
            ]
            scores = await _batched_score(ContextPrecision(llm=judge_llm), inputs, samples, status_cb, "Context Precision")
            df = _score_df("context_precision", samples, scores)
            results["context_precision"] = df
            logfire.info("Context Precision results DONE", avg=round(df["context_precision"].mean(), 3))

        await _cooldown(COOLDOWN_STANDARD, "Context Precision", status_cb)

        # 4. Context Recall
        if status_cb:
            status_cb("4/6 Running Context Recall metric...")
        with logfire.span("Exp-4 : Context Recall"):
            inputs = [
                {
                    "user_input": s["question"],
                    "retrieved_contexts": s["actual_contexts"],
                    "reference": s["reference"],
                }
                for s in samples
            ]
            all_scores = await _batched_score(
                ContextRecall(llm=judge_llm),
                inputs,
                samples,
                status_cb,
                "Context Recall",
            )
            df = _score_df("context_recall", samples, all_scores)
            results["context_recall"] = df
            logfire.info("Context Recall results DONE", avg=round(df["context_recall"].mean(), 3))

        await _cooldown(COOLDOWN_STANDARD, "Context Recall", status_cb)

        # 5. Answer Correctness
        if status_cb:
            status_cb("5/6 Running Answer Correctness metric...")
        with logfire.span("Exp-5 : Answer Correctness"):
            inputs = [
                {
                    "user_input": s["question"],
                    "response": s["actual_response"],
                    "reference": s["reference"],
                }
                for s in samples
            ]
            all_scores = await _batched_score(
                AnswerCorrectness(llm=judge_llm, embeddings=ragas_embeddings),
                inputs,
                samples,
                status_cb,
                "Answer Correctness",
            )
            df = _score_df("answer_correctness", samples, all_scores)
            results["answer_correctness"] = df
            logfire.info("Answer Correctness results DONE", avg=round(df["answer_correctness"].mean(), 3))

        await _cooldown(COOLDOWN_STANDARD, "Answer Correctness", status_cb)

        # 6. Context Relevance
        if status_cb:
            status_cb("6/6 Tool Correctness metric...")
        with logfire.span("Exp-6 : Tool Correctness"):
            total_rows = []
            for s in samples:
                called = set(s.get("actual_tools_called") or [])
                expected = set(s.get("expected_tools") or [])
                union = len(called | expected)
                score = len(called & expected) / union if union > 0 else 0
                total_rows.append({
                    "question": s["question"][:65],
                    "tool_correctness": round(score, 3)
                })
            df = pd.DataFrame(total_rows)
            results["tool_correctness"] = df
            logfire.info(f"Tool Correctness results DONE", avg=round(df["tool_correctness"].mean(), 3))

        if status_cb:
            status_cb("All metrics completed")

    return results