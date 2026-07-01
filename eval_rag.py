"""RAG grounding-rate evaluation harness for the M11 Integration.

Methodology (RAG grounding rate -- citation-resolves-to-retrieved-chunk):

Filter to the question_ids in the gold fixture (`data/rag_questions.json`).
For each question: (i) call POST /rag/answer; (ii) read the candidate set
from the response's `retrieved` field (each entry carries a `chunk_id`).
A response is grounded iff (a) `response.citations` has length >= 1, AND
(b) every `chunk_id` in `response.citations` is in the candidate set for
the same question. Decline-exclusion: if
`response.answer` is exactly the canonical decline string (case-sensitive,
punctuation-sensitive, exact match against "I cannot answer this from the
available sources."), the question is excluded from the denominator (counted
as "declined", not "ungrounded"). Aggregate as grounding rate = grounded /
(total - declined). Threshold floor: grounding rate >= 0.85. Edge case: if
every question declines, the denominator is 0; the report writes `0.0 (all
declined)` rather than dividing by zero.

This methodology paragraph appears verbatim in the integration spec, the
learner Integration Task page, and this docstring -- per the Evaluation
Methodology Rule.
"""

import json
import os
from typing import Tuple

import httpx

from lib.grounding_scorer import is_decline, is_grounded


API_URL = os.environ.get("API_URL", "http://localhost:8000")
FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "data", "rag_questions.json")


def load_fixture():
    """Return the gold fixture as a list of {question_id, question, k, ...}."""
    with open(FIXTURE_PATH) as fh:
        return json.load(fh)


def run() -> Tuple[float, list]:
    """Run the harness end-to-end. Returns (grounding_rate, per_question_results)."""
    fixture = load_fixture()
    per_question_results = []
    grounded = 0
    total = len(fixture)
    declined = 0

    for question in fixture:
        qid = question["question_id"]
        q_text = question["question"]
        k = question["k"]

        response = httpx.post(f"{API_URL}/rag/answer", json={"question": q_text, "k": k})
        response.raise_for_status()
        resp_json = response.json()

        candidate_ids = [c["chunk_id"] for c in resp_json.get("retrieved", [])]
        citation_ids = [c["chunk_id"] for c in resp_json.get("citations", [])]

        if is_decline(resp_json):
            declined += 1
            per_question_results.append({
                "question_id": qid,
                "question": q_text,
                "answer": resp_json["answer"],
                "citations": citation_ids,
                "retrieved": candidate_ids,
                "grounded": False,
                "declined": True,
            })
        else:
            is_g = is_grounded(resp_json, candidate_ids)
            if is_g:
                grounded += 1
            per_question_results.append({
                "question_id": qid,
                "question": q_text,
                "answer": resp_json["answer"],
                "citations": citation_ids,
                "retrieved": candidate_ids,
                "grounded": is_g,
                "declined": False,
            })

    denominator = total - declined
    if denominator == 0:
        grounding_rate = 0.0
    else:
        grounding_rate = grounded / denominator
    return grounding_rate, per_question_results
