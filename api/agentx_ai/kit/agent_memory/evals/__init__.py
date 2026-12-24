"""Evaluation corpora + scoring for the memory eval harnesses.

``recall_corpus`` — golden-set dataclasses + the builtin corpus for ``eval_recall``.
``recall_scoring`` — pure ranking-metric functions (no Django or store imports).
``recall_compare`` — pure comparison of two sets of saved ``eval_recall`` runs (``--compare``).
"""
