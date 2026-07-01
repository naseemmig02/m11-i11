"""NL -> Cypher exact-match evaluation harness for the M11 Integration.

Methodology (NL -> Cypher exact-match -- post-normalization string equality):

Filter predictions to the question_ids in the gold fixture
(`data/kg_questions.json`). Normalize both predicted Cypher and gold Cypher
using `re.sub(r"\s+", " ", s).strip()` (whitespace collapse + leading/trailing
strip), then uppercase the seven Cypher keywords MATCH, RETURN, WHERE,
OPTIONAL, WITH, LIMIT, ORDER BY in both strings using case-insensitive
substitution. Exact-match = the normalized predicted string equals the
normalized gold string. Aggregate as fraction of questions where exact-match
is True. Exclude from the denominator any question for which the `/kg/query`
endpoint returned HTTP 422 with `UnsupportedQueryError` (the W9B mapper's
documented "not supported by the bounded schema" response). Threshold floor:
exact-match >= 0.80. Tie-breaking: not applicable (the comparison is binary).

This methodology paragraph appears verbatim in the integration spec, the
learner Integration Task page, and this docstring -- per the Evaluation
Methodology Rule.
"""

import json
import os
from typing import Tuple

import httpx

from lib.cypher_normalizer import normalize_cypher


API_URL = os.environ.get("API_URL", "http://localhost:8000")
FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "data", "kg_questions.json")


def load_fixture():
    """Return the gold fixture as a list of {question_id, question, gold_cypher}."""
    with open(FIXTURE_PATH) as fh:
        return json.load(fh)


def run() -> Tuple[float, list]:
    """Run the harness end-to-end. Returns (exact_match_rate, per_question_results)."""
    fixture = load_fixture()
    per_question_results = []
    matched = 0
    total = len(fixture)
    excluded = 0
    
    for question in fixture:
        qid = question["question_id"]
        q_text = question["question"]
        gold_cypher = question["gold_cypher"]
        
        try:
            response = httpx.post(f"{API_URL}/kg/query", json={"question": q_text})
            response.raise_for_status()
            pred_cypher = response.json()["cypher"]
            
            normalized_gold = normalize_cypher(gold_cypher)
            normalized_pred = normalize_cypher(pred_cypher)
            is_match = normalized_gold == normalized_pred
            if is_match:
                matched += 1
            
            per_question_results.append({
                "question_id": qid,
                "question": q_text,
                "gold_cypher": gold_cypher,
                "pred_cypher": pred_cypher,
                "normalized_gold": normalized_gold,
                "normalized_pred": normalized_pred,
                "exact_match": is_match,
                "excluded": False,
                "error": None,
            })
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 422:
                detail = e.response.json().get("detail", {})
                if detail.get("reason") == "UnsupportedQueryError":
                    excluded += 1
                    per_question_results.append({
                        "question_id": qid,
                        "question": q_text,
                        "gold_cypher": gold_cypher,
                        "pred_cypher": None,
                        "normalized_gold": None,
                        "normalized_pred": None,
                        "exact_match": False,
                        "excluded": True,
                        "error": "UnsupportedQueryError",
                    })
                else:
                    per_question_results.append({
                        "question_id": qid,
                        "question": q_text,
                        "gold_cypher": gold_cypher,
                        "pred_cypher": None,
                        "normalized_gold": None,
                        "normalized_pred": None,
                        "exact_match": False,
                        "excluded": False,
                        "error": str(e),
                    })
            else:
                per_question_results.append({
                    "question_id": qid,
                    "question": q_text,
                    "gold_cypher": gold_cypher,
                    "pred_cypher": None,
                    "normalized_gold": None,
                    "normalized_pred": None,
                    "exact_match": False,
                    "excluded": False,
                    "error": str(e),
                })
    
    denominator = total - excluded
    exact_match_rate = matched / denominator if denominator != 0 else 0.0
    return exact_match_rate, per_question_results
