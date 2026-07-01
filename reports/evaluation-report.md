# Evaluation Report
## Headline
- NER Precision: 1.0000
- NER Recall: 1.0000
- NER F1: 1.000
- NL->Cypher Exact Match: 1.000
- RAG Grounding Rate: 1.000

## Methodologies
### NER F1
NER F1 evaluation harness for the M11 Integration.

Methodology (NER F1 -- token-level entity exact-match):

Filter the predictions to the document_ids present in the gold fixture
(`data/ner_conll30.json`); discard predictions for any other document_id. An
entity is a true positive (TP) iff a gold entity with the same `entity_text`
AND the same `entity_label` exists in the same `document_id` (string-equality
on `entity_text`; string-equality on `entity_label`; whitespace is not
normalized -- the M6 NER pipeline already returns trimmed entity text). An
entity in predictions with no matching gold entity is a false positive (FP).
A gold entity with no matching prediction is a false negative (FN). Compute
precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2*P*R / (P + R).
Aggregate micro-averaged across documents -- sum TPs / FPs / FNs across all 30
documents, then compute. Threshold floor: F1 >= 0.65. NaN handling: if
TP + FP = 0, precision is 0; if TP + FN = 0, recall is 0; if both are 0, F1
is 0 (not NaN -- the report writes `0.0`, not `nan`).

This methodology paragraph appears verbatim in the integration spec, the
learner Integration Task page, and this docstring -- per the Evaluation
Methodology Rule.
### NL->Cypher Exact Match
NL -> Cypher exact-match evaluation harness for the M11 Integration.

Methodology (NL -> Cypher exact-match -- post-normalization string equality):

Filter predictions to the question_ids in the gold fixture
(`data/kg_questions.json`). Normalize both predicted Cypher and gold Cypher
using `re.sub(r"\s+", " ", s).strip()` (whitespace collapse + leading/trailing
strip), then uppercase the seven Cypher keywords MATCH, RETURN, WHERE,
OPTIONAL, WITH, LIMIT, ORDER BY in both strings using case-insensitive
substitution. Exact-match = the normalized predicted string equals the
normalized gold string. Aggregate as fraction of questions where exact-match
is True. Exclude from the denominator any question for which the `the KG query endpoint`
endpoint returned HTTP 422 with `UnsupportedQueryError` (the W9B mapper's
documented "not supported by the bounded schema" response). Threshold floor:
exact-match >= 0.80. Tie-breaking: not applicable (the comparison is binary).

This methodology paragraph appears verbatim in the integration spec, the
learner Integration Task page, and this docstring -- per the Evaluation
Methodology Rule.
### RAG Grounding Rate
RAG grounding-rate evaluation harness for the M11 Integration.

Methodology (RAG grounding rate -- citation-resolves-to-retrieved-chunk):

Filter to the question_ids in the gold fixture (`data/rag_questions.json`).
For each question: (i) call POST the RAG answer endpoint; (ii) read the candidate set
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

## Per-Endpoint Detail
### NER (/extract)
| Document ID | TP | FP | FN |
|-------------|----|----|----|
| doc-001 | 3 | 0 | 0 |
| doc-002 | 3 | 0 | 0 |
| doc-003 | 1 | 0 | 0 |
| doc-004 | 2 | 0 | 0 |
| doc-005 | 2 | 0 | 0 |
| doc-006 | 2 | 0 | 0 |
| doc-007 | 2 | 0 | 0 |
| doc-008 | 2 | 0 | 0 |
| doc-009 | 2 | 0 | 0 |
| doc-010 | 3 | 0 | 0 |
| doc-011 | 2 | 0 | 0 |
| doc-012 | 2 | 0 | 0 |
| doc-013 | 3 | 0 | 0 |
| doc-014 | 2 | 0 | 0 |
| doc-015 | 3 | 0 | 0 |
| doc-016 | 3 | 0 | 0 |
| doc-017 | 2 | 0 | 0 |
| doc-018 | 2 | 0 | 0 |
| doc-019 | 2 | 0 | 0 |
| doc-020 | 3 | 0 | 0 |
| doc-021 | 3 | 0 | 0 |
| doc-022 | 2 | 0 | 0 |
| doc-023 | 3 | 0 | 0 |
| doc-024 | 3 | 0 | 0 |
| doc-025 | 2 | 0 | 0 |
| doc-026 | 2 | 0 | 0 |
| doc-027 | 3 | 0 | 0 |
| doc-028 | 2 | 0 | 0 |
| doc-029 | 2 | 0 | 0 |
| doc-030 | 3 | 0 | 0 |

#### Sample Failures
- No failures

### KG (/kg/query)
| Question ID | Exact Match | Excluded |
|-------------|-------------|----------|
| kg-001 | True | False |
| kg-002 | True | False |
| kg-003 | True | False |
| kg-004 | True | False |
| kg-005 | True | False |
| kg-006 | True | False |
| kg-007 | True | False |
| kg-008 | True | False |
| kg-009 | True | False |
| kg-010 | True | False |
| kg-011 | True | False |
| kg-012 | True | False |
| kg-013 | True | False |
| kg-014 | True | False |
| kg-015 | True | False |
| kg-016 | True | False |
| kg-017 | True | False |
| kg-018 | True | False |
| kg-019 | True | False |
| kg-020 | True | False |
| kg-021 | True | False |
| kg-022 | True | False |
| kg-023 | True | False |
| kg-024 | True | False |
| kg-025 | False | True |

#### Sample Failures
- No failures

### RAG (/rag/answer)
| Question ID | Grounded | Declined |
|-------------|----------|----------|
| rag-001 | True | False |
| rag-002 | True | False |
| rag-003 | True | False |
| rag-004 | True | False |
| rag-005 | True | False |
| rag-006 | True | False |
| rag-007 | True | False |
| rag-008 | True | False |
| rag-009 | True | False |
| rag-010 | True | False |
| rag-011 | True | False |
| rag-012 | True | False |
| rag-013 | True | False |
| rag-014 | True | False |
| rag-015 | True | False |
| rag-016 | True | False |
| rag-017 | True | False |
| rag-018 | True | False |
| rag-019 | True | False |
| rag-020 | True | False |

#### Sample Failures
- No failures

## Derived /metrics Signals
This section shows p95 latency, error rate, and total request count per endpoint:
| Endpoint | P95 Latency (s) | Error Rate | Total Requests |
|----------|-----------------|------------|----------------|
| /extract | 0.004831 | 0.000 | 120 |
| /kg/query | 0.004798 | 0.040 | 100 |
| /rag/answer | 0.004810 | 0.000 | 80 |
