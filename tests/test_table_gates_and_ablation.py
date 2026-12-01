"""WP06 Verification: Table Studio Gates T0-T5 and Benchmark/Ablation Mode."""

from __future__ import annotations

import copy
from pathlib import Path

from fastapi.testclient import TestClient

from danqing.table_compute import compute_statistical_table
from danqing.table_gates import canonical_grid_sha256, run_table_gates
from danqing.table_studio import parse_tabular_bytes
from web.backend.app import app

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "bench" / "tables" / "out"
client = TestClient(app)


def test_table_gates_pass_subject_table1_and_replicate_collapse() -> None:
    raw1 = (OUT_DIR / "cleveland_patients_raw.csv").read_bytes()
    snap1 = parse_tabular_bytes(raw1, filename="cleveland_patients_raw.csv")
    res1 = compute_statistical_table(
        raw_grid=snap1.grid,
        header_rows=(0, 0),
        body_range=(1, len(snap1.grid) - 1),
        decimal_comma=False,
        source_meta=snap1.source,
        mode="subject_table1",
        options={"group_col": 1, "continuous_mode": "auto", "include_overall": True, "adjust_p": True},
        lang="en",
    )
    tg1 = res1["table_gates"]
    assert tg1["overall_pass"] is True, tg1["violations"]
    assert all(g["passed"] for g in tg1["gates"].values())

    raw2 = (OUT_DIR / "wdbc_biopsy_replicates.csv").read_bytes()
    snap2 = parse_tabular_bytes(raw2, filename="wdbc_biopsy_replicates.csv")
    res2 = compute_statistical_table(
        raw_grid=snap2.grid,
        header_rows=(0, 0),
        body_range=(1, len(snap2.grid) - 1),
        decimal_comma=False,
        source_meta=snap2.source,
        mode="replicate_collapse",
        options={"summary_mode": "parametric", "effect_metric": "auto", "paired": False},
        lang="en",
    )
    tg2 = res2["table_gates"]
    assert tg2["overall_pass"] is True, tg2["violations"]
    assert all(g["passed"] for g in tg2["gates"].values())


def test_benchmark_ablation_smart_detect_compute_and_gates() -> None:
    tsv_bytes = (
        "Method\tFold\tAccuracy\tMAE\tLatency_ms\n"
        "Baseline_ViT\t1\t0.812\t0.145\t42.0\n"
        "Baseline_ViT\t2\t0.818\t0.141\t41.5\n"
        "Baseline_ViT\t3\t0.809\t0.148\t43.1\n"
        "Baseline_ViT\t4\t0.815\t0.143\t42.4\n"
        "Ablation_NoG0\t1\t0.854\t0.112\t36.0\n"
        "Ablation_NoG0\t2\t0.861\t0.109\t35.4\n"
        "Ablation_NoG0\t3\t0.849\t0.115\t36.8\n"
        "Ablation_NoG0\t4\t0.858\t0.110\t35.9\n"
        "Danqing_Full\t1\t0.931\t0.061\t18.2\n"
        "Danqing_Full\t2\t0.936\t0.058\t17.9\n"
        "Danqing_Full\t3\t0.928\t0.063\t18.5\n"
        "Danqing_Full\t4\t0.934\t0.059\t18.1\n"
    ).encode("utf-8")
    snap = parse_tabular_bytes(tsv_bytes, filename="ablation_runs.tsv")
    sc = snap.suggestions["smart_compute"]
    assert sc is not None
    assert sc["kind"] == "benchmark_ablation"

    res = compute_statistical_table(
        raw_grid=snap.grid,
        header_rows=(0, 0),
        body_range=(1, len(snap.grid) - 1),
        decimal_comma=False,
        source_meta=snap.source,
        mode="benchmark_ablation",
        options={"baseline_method": "Baseline_ViT", "paired": True},
        lang="en",
    )
    tg = res["table_gates"]
    assert tg["overall_pass"] is True, tg["violations"]
    assert tg["gates"]["T3_statistical_test_reproducibility"]["tests_verified"] == 2
    assert tg["gates"]["T4_fdr_and_significance_consistency"]["checked_fdr"] == 2

    hdrs = res["snapshot"]["grid"][0]
    assert "Accuracy (↑)" in hdrs
    assert "MAE (↓)" in hdrs
    assert "Latency_ms (↓)" in hdrs or "Latency ms (↓)" in hdrs

    hi = res["structure"]["highlightCells"]
    best_by_metric = {item["metric"]: item["row"] for item in hi["best"]}
    second_by_metric = {item["metric"]: item["row"] for item in hi["secondBest"]}
    assert best_by_metric == {"Accuracy": 2, "MAE": 2, "Latency_ms": 2}
    assert second_by_metric == {"Accuracy": 1, "MAE": 1, "Latency_ms": 1}


def test_table_gates_catch_all_adversarial_corruptions() -> None:
    raw_grid = [
        ["Arm", "Value", "P_raw"],
        ["Ctrl", "10.0", ""],
        ["Ctrl", "11.0", ""],
        ["Ctrl", "10.5", ""],
        ["Treat", "15.0", ""],
        ["Treat", "16.0", ""],
        ["Treat", "15.5", ""],
    ]
    sha = "a" * 64
    base_checks = {
        "value_checks": [{"row": 0, "col": 1, "expected": 10.5, "decimals": 1}],
        "denominator_checks": [{"n_total": 6, "n_obs": 6, "n_missing": 0, "group_ns": [3, 3]}],
        "stat_test_checks": [
            {
                "row": 0,
                "col": 2,
                "raw_groups": [[10.0, 11.0, 10.5], [15.0, 16.0, 15.5]],
                "test_name": "welch",
                "expected_p": 0.00019992,
                "tol": 1e-4,
            }
        ],
        "fdr_checks": [{"row": 0, "p_val": 0.0002, "q_val": 0.0004}, {"row": 1, "p_val": 0.08, "q_val": 0.08}],
        "star_checks": [{"row": 1, "p_val": 0.08, "star": "ns"}],
    }
    good_hdr = ["Characteristic", "Ctrl (n=3)", "P value", "FDR", "Sig"]
    good_body = [
        ["Outcome^a", "10.5", "0.0002", "0.0004", "***"],
        ["Binary, n (%)^b", "1", "0.0800", "0.0800", "ns"],
        ["Positive", "2 (66.7%)", "", "", ""],
    ]
    clean = run_table_gates(
        raw_grid,
        good_hdr,
        good_body,
        raw_source_sha256=sha,
        spanners=[{"label": "Stats", "columnIds": ["c2", "c3", "c4"]}],
        recompute_checks=base_checks,
    )
    assert clean["overall_pass"] is True, clean["violations"]

    # T0: Missing SHA-256 or tampered compiled hash
    bad_t0 = run_table_gates(raw_grid, good_hdr, good_body, raw_source_sha256="", recompute_checks=base_checks)
    assert bad_t0["gates"]["T0_raw_snapshot_binding"]["passed"] is False

    # T1: Digit tamper (10.5 -> 12.5)
    body_t1 = copy.deepcopy(good_body)
    body_t1[0][1] = "12.5"
    bad_t1 = run_table_gates(raw_grid, good_hdr, body_t1, raw_source_sha256=sha, recompute_checks=base_checks)
    assert bad_t1["gates"]["T1_numerical_conservation"]["passed"] is False

    # T2: Denominator sum != n_obs
    checks_t2 = copy.deepcopy(base_checks)
    checks_t2["denominator_checks"] = [{"n_total": 6, "n_obs": 6, "n_missing": 0, "group_ns": [3, 4]}]
    bad_t2 = run_table_gates(raw_grid, good_hdr, good_body, raw_source_sha256=sha, recompute_checks=checks_t2)
    assert bad_t2["gates"]["T2_denominator_and_missingness"]["passed"] is False

    # T3: P-value hallucination (`<0.001` replaced with 0.045 or vice versa)
    body_t3 = copy.deepcopy(good_body)
    body_t3[0][2] = "0.0450"
    bad_t3 = run_table_gates(raw_grid, good_hdr, body_t3, raw_source_sha256=sha, recompute_checks=base_checks)
    assert bad_t3["gates"]["T3_statistical_test_reproducibility"]["passed"] is False

    # T4: Fabricated star (`***` for p=0.08) + broken FDR (q < p) + out-of-range p > 1
    body_t4 = copy.deepcopy(good_body)
    body_t4[1][4] = "***"
    checks_t4 = copy.deepcopy(base_checks)
    checks_t4["star_checks"] = [{"row": 1, "p_val": 0.08, "star": "***"}]
    checks_t4["fdr_checks"] = [{"row": 0, "p_val": 0.05, "q_val": 0.01}]
    bad_t4 = run_table_gates(raw_grid, good_hdr, body_t4, raw_source_sha256=sha, recompute_checks=checks_t4)
    assert bad_t4["gates"]["T4_fdr_and_significance_consistency"]["passed"] is False

    body_t4_oob = copy.deepcopy(good_body)
    body_t4_oob[0][2] = "1.50"
    bad_t4_oob = run_table_gates(raw_grid, good_hdr, body_t4_oob, raw_source_sha256=sha)
    assert bad_t4_oob["gates"]["T4_fdr_and_significance_consistency"]["passed"] is False

    # T5: Ragged row + overlapping spanners
    body_t5 = copy.deepcopy(good_body)
    body_t5[0] = body_t5[0][:-1]
    bad_t5 = run_table_gates(
        raw_grid,
        good_hdr,
        body_t5,
        raw_source_sha256=sha,
        spanners=[
            {"label": "A", "columnIds": ["c1", "c2"]},
            {"label": "B", "columnIds": ["c2", "c3"]},
        ],
    )
    assert bad_t5["gates"]["T5_publication_three_line_structure"]["passed"] is False


def test_table_api_compute_ablation_and_audit_routes() -> None:
    raw_grid = [
        ["Model", "Seed", "AUROC", "RMSE"],
        ["Baseline", "0", "0.780", "0.420"],
        ["Baseline", "1", "0.790", "0.410"],
        ["Baseline", "2", "0.785", "0.415"],
        ["Ours", "0", "0.910", "0.210"],
        ["Ours", "1", "0.920", "0.200"],
        ["Ours", "2", "0.915", "0.205"],
    ]
    r_comp = client.post(
        "/api/v2/tables/compute",
        json={
            "grid": raw_grid,
            "header_rows": [0, 0],
            "body_range": [1, len(raw_grid) - 1],
            "decimal_comma": False,
            "source": {"filename": "cv.csv"},
            "mode": "benchmark_ablation",
            "options": {"baseline_method": "Baseline"},
            "lang": "en",
        },
    )
    assert r_comp.status_code == 200
    payload = r_comp.json()
    assert payload["table_gates"]["overall_pass"] is True

    sha = canonical_grid_sha256(raw_grid[0], raw_grid[1:])
    r_aud = client.post(
        "/api/v2/tables/audit",
        json={
            "raw_grid": raw_grid,
            "compiled_headers": raw_grid[0],
            "compiled_body": raw_grid[1:],
            "raw_source_sha256": sha,
            "mode": "passthrough",
        },
    )
    assert r_aud.status_code == 200
    assert r_aud.json()["overall_pass"] is True
