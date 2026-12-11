# Gold Classic 20K Open Reproducible Benchmark Package

Open-access literature provenance manifest and distilled empirical figure norms packaged with Danqing `v1.4.0`.

## Contents

- `manifest_gold_classic_20000.tsv.gz`: `20,000` open-access PubMed Central articles (`20,000` unique PMCIDs, `>= 137` citations each, spanning landmark biomedical, clinical, omics atlas, TCGA, and computational methodology papers).
- `verify_gold_classic_20k.py`: Deterministic verification script checking row uniqueness, citation floor (`>= 137`), zero split overlap across `LEARN_16000` / `DEV_2000` / `VAL_2000`, and alignment with [`../../core/danqing/data/gold_classic_20k_figure_norms.json`](../../core/danqing/data/gold_classic_20k_figure_norms.json) (`98,606` figures across `19,645` full-text open-access XML articles, including `15,933` TCGA figures).

## Verify Locally

```bash
python benchmarks/gold_classic_20k/verify_gold_classic_20k.py
```

Checks performed:
1. `rows == 20000` and `unique_pmcids == 20000`
2. `min_cited_by >= 137`
3. `0` PMCID overlap between `LEARN_16000`, `DEV_2000`, and `VAL_2000`
4. Monotonic `min <= p25 <= p50 <= p75` empirical figure panel-count and caption-word distributions across all modalities and paper archetypes in `gold_classic_20k_figure_norms.json`.
