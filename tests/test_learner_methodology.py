"""YOUR tests for the evaluation methodology helpers.

Per the integration guide, write at least 3 substantive tests against the
scorer helpers in `lib/`. At least 1 assertion per test. The autograder
enforces the structure via AST.
"""

import pytest

from lib import ner_scorer
from lib import cypher_normalizer
from lib import grounding_scorer


def test_ner_scorer_handles_perfect_match():
    """compute_micro_f1 returns (1.0, 1.0, 1.0) on identical predictions and gold."""
    predictions_by_doc = {
        "doc1": [{"entity_text": "Apple", "entity_label": "ORG"}],
        "doc2": [{"entity_text": "Google", "entity_label": "ORG"}, {"entity_text": "San Francisco", "entity_label": "LOC"}],
    }
    gold_by_doc = {
        "doc1": [{"entity_text": "Apple", "entity_label": "ORG"}],
        "doc2": [{"entity_text": "Google", "entity_label": "ORG"}, {"entity_text": "San Francisco", "entity_label": "LOC"}],
    }
    precision, recall, f1 = ner_scorer.compute_micro_f1(predictions_by_doc, gold_by_doc)
    assert precision == 1.0
    assert recall == 1.0
    assert f1 == 1.0


def test_ner_scorer_handles_zero_match():
    """compute_micro_f1 returns (0.0, 0.0, 0.0) on disjoint predictions and gold."""
    predictions_by_doc = {
        "doc1": [{"entity_text": "Microsoft", "entity_label": "ORG"}],
    }
    gold_by_doc = {
        "doc1": [{"entity_text": "Apple", "entity_label": "ORG"}],
    }
    precision, recall, f1 = ner_scorer.compute_micro_f1(predictions_by_doc, gold_by_doc)
    assert precision == 0.0
    assert recall == 0.0
    assert f1 == 0.0


def test_cypher_normalizer_collapses_whitespace():
    """normalize_cypher collapses runs of whitespace to a single space and uppercases keywords."""
    input_cypher = "match   (n)\n where  n.name = 'test'\n return  n"
    normalized = cypher_normalizer.normalize_cypher(input_cypher)
    assert normalized == "MATCH (n) WHERE n.name = 'test' RETURN n"


def test_cypher_normalizer_uppercases_order_by():
    """normalize_cypher correctly handles 'ORDER BY' as a single keyword."""
    input_cypher = "match (n) order by n.name"
    normalized = cypher_normalizer.normalize_cypher(input_cypher)
    assert normalized == "MATCH (n) ORDER BY n.name"


def test_grounding_scorer_excludes_declines():
    """is_decline returns True for the canonical decline string only."""
    assert grounding_scorer.is_decline({"answer": "I cannot answer this from the available sources."}) is True
    assert grounding_scorer.is_decline({"answer": "Hello"}) is False
    assert grounding_scorer.is_decline({"answer": "I cannot answer this from the available sources"}) is False  # missing period


def test_grounding_scorer_is_grounded():
    """is_grounded returns True when all citations are in retrieved, and False otherwise."""
    assert grounding_scorer.is_grounded({"citations": [{"chunk_id": "chunk-1"}, {"chunk_id": "chunk-2"}]}, ["chunk-1", "chunk-2", "chunk-3"]) is True
    assert grounding_scorer.is_grounded({"citations": [{"chunk_id": "chunk-1"}]}, ["chunk-1"]) is True
    assert grounding_scorer.is_grounded({"citations": []}, ["chunk-1"]) is False
    assert grounding_scorer.is_grounded({"citations": [{"chunk_id": "chunk-4"}]}, ["chunk-1", "chunk-2"]) is False
