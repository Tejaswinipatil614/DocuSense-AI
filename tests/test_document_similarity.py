"""Tests for modules.document_similarity."""

from modules.document_similarity import compare_documents, compute_similarity_matrix


DOC_HEALTH_A = """
Artificial intelligence improves medical imaging diagnostics, radiology workflows, and
patient outcomes in modern hospitals. Deep learning algorithms detect anomalies in MRI
scans while clinical teams monitor accuracy and healthcare compliance standards.
"""

DOC_HEALTH_B = """
Healthcare institutions deploy machine learning and artificial intelligence models for
radiology imaging, patient triage, and clinical record summarization. Hospitals report
faster diagnostic turnaround and improved patient care outcomes.
"""

DOC_COOKING = """
Sourdough baking requires flour, water, salt, and wild yeast fermentation. Bakers fold
the dough gently over several hours before scoring the crust and baking inside a hot
cast-iron oven until golden brown.
"""


def test_identical_documents_have_high_similarity():
    res = compare_documents("a.pdf", DOC_HEALTH_A, 2, "a_copy.pdf", DOC_HEALTH_A, 2)
    assert res.similarity_percentage >= 99.0
    assert res.vocabulary_jaccard == 100.0
    assert len(res.unique_doc1_keywords) == 0
    assert len(res.unique_doc2_keywords) == 0


def test_related_documents_higher_than_unrelated():
    related = compare_documents("a.pdf", DOC_HEALTH_A, 2, "b.pdf", DOC_HEALTH_B, 3)
    unrelated = compare_documents("a.pdf", DOC_HEALTH_A, 2, "c.pdf", DOC_COOKING, 1)

    assert related.similarity_percentage > unrelated.similarity_percentage
    assert related.common_keywords
    assert unrelated.unique_doc1_keywords
    assert unrelated.unique_doc2_keywords
    assert related.doc1_stats["pages"] == 2
    assert related.doc2_stats["pages"] == 3


def test_similarity_handles_empty_document():
    res = compare_documents("a.pdf", DOC_HEALTH_A, 1, "empty.pdf", "", 0)
    assert res.similarity_score == 0.0
    assert res.similarity_percentage == 0.0


def test_compute_similarity_matrix():
    matrix = compute_similarity_matrix(
        {
            "health_a.pdf": DOC_HEALTH_A,
            "health_b.pdf": DOC_HEALTH_B,
            "cooking.pdf": DOC_COOKING,
        }
    )
    assert matrix.shape == (3, 3)
    assert matrix.loc["health_a.pdf", "health_a.pdf"] == 100.0
    assert matrix.loc["health_a.pdf", "health_b.pdf"] > matrix.loc["health_a.pdf", "cooking.pdf"]
