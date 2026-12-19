"""Which benchmark datasets a pretrained model may have seen during training (benchmark contamination).

Values: "yes" = in the documented training corpus, "no" = documented as held out (zero-shot),
"not listed" = absent from the documented training lists, but not explicitly excluded.
Models fitted from scratch on each training window have no pretraining and are not listed here.

Sources (checked 28 Oct 2026):
- Chronos paper, arXiv 2403.07815, Table 3: M4 Hourly + Monthly = in-domain (trained on);
  M5 = zero-shot ("not used in training Chronos models"). TourismLarge (our tourism) is not listed.
- Chronos-2 report, arXiv 2510.15821, Table 6: M4 Daily/Hourly/Monthly/Weekly in the training corpus;
  "None of these datasets [Chronos Benchmark II, includes M5] were included in the training corpus of Chronos-2".
  Corpus also uses a subset of GIFT-Eval Pretrain, not checked for TourismLarge -> "not listed".
- Chronos-Bolt model card: training datasets not listed; evaluated zero-shot on Benchmark II (includes M5)
  "despite having no prior exposure". M4 = "yes" is an inference (same team, same corpus as Chronos).
"""

_CHRONOS = {"m4_monthly": "yes", "m4_hourly": "yes", "m5": "no", "tourism": "not listed"}

SEEN_IN_PRETRAINING = {
    "Chronos-Bolt-tiny": _CHRONOS,
    "Chronos-Bolt-small": _CHRONOS,
    "Chronos-2": _CHRONOS,
}


def seen_in_pretraining(model: str, dataset: str) -> str:
    """Contamination status; "-" for models without pretraining, "unknown" for an unchecked dataset."""
    if model not in SEEN_IN_PRETRAINING:
        return "-"
    return SEEN_IN_PRETRAINING[model].get(dataset, "unknown")
