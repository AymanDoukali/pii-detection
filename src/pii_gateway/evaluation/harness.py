"""Eval harness: runs a predictor over a set of examples and reports metrics.

At this stage (week 1) there's no real model and no curated benchmark yet --
this harness's job is to establish the contract (predictor in, examples in,
report out) and prove it works end-to-end against a trivial predictor, per
the tracker's Week 1 exit criterion. Real model + benchmark evaluation reuse
this same harness later without changes.
"""

from dataclasses import dataclass, field
from typing import Callable

from pii_gateway.evaluation.metrics import Counts, score_spans
from pii_gateway.evaluation.tiers import get_tier

# A predictor is any callable that takes raw text and returns predicted
# spans in the same shape as gold spans ({"label", "start", "end"}, plus
# whatever else it wants to include -- score_spans() only reads those three
# fields). No formal Protocol class: a bare Callable type alias is
# sufficient at this stage and documents the contract just as clearly.
Predictor = Callable[[str], list[dict]]


@dataclass
class EvaluationReport:
    """The full output of evaluate(): per-category, per-tier, and global
    metrics, plus the raw per-category Counts in case a caller needs to
    recompute or combine reports (e.g. summing across benchmark shards).
    """

    per_category: dict[str, Counts] = field(default_factory=dict)
    per_tier: dict[int | None, Counts] = field(default_factory=dict)

    @property
    def global_recall(self) -> float:
        """Micro recall across ALL categories and tiers combined -- the
        CLAUDE.md headline metric.
        """
        return self._global_counts().recall

    @property
    def global_precision(self) -> float:
        """Micro precision across ALL categories and tiers combined."""
        return self._global_counts().precision

    def _global_counts(self) -> Counts:
        total = Counts()
        for counts in self.per_category.values():
            total = total + counts
        return total


def evaluate(predictor: Predictor, examples: list[dict]) -> EvaluationReport:
    """Run `predictor` over `examples` and compute an EvaluationReport.

    Args:
        predictor: a Predictor (text -> predicted spans), e.g. a fine-tuned
            model's inference call, a regex baseline, or (as in this week's
            "dummy model" smoke test) a trivial stand-in.
        examples: a list of {"text": str, "gold_spans": list[dict]} dicts.

    Returns:
        An EvaluationReport with per-category and per-tier Counts, from
        which precision/recall/F1 (per category or tier) and the global
        micro recall/precision are all derived.
    """
    per_category: dict[str, Counts] = {}

    for example in examples:
        predicted_spans = predictor(example["text"])
        example_scores = score_spans(example["gold_spans"], predicted_spans)

        for label, counts in example_scores.items():
            per_category[label] = per_category.get(label, Counts()) + counts

    per_tier: dict[int | None, Counts] = {}
    for label, counts in per_category.items():
        tier = get_tier(label)
        per_tier[tier] = per_tier.get(tier, Counts()) + counts

    return EvaluationReport(per_category=per_category, per_tier=per_tier)
