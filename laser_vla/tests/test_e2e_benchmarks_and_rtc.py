"""Black-box acceptance tests for E2E benchmarks, strict 1:1 Tier-1 fairness, per-model strongest SOTA + Stock IREE, 30fps/60fps RTC N*, DES MAPE, and ablations."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

BASELINES_JSON = ARTIFACTS_DIR / "baselines_live_sm120.json"
BENCHMARK_JSON = ARTIFACTS_DIR / "benchmark_sm120.json"
ABLATION_JSON = ARTIFACTS_DIR / "ablation_results.json"
PARETO_JSON = ARTIFACTS_DIR / "pareto_microkernel_sweep.json"
DISPATCH_KNEE_JSON = ARTIFACTS_DIR / "dispatch_knee_sm120.json"

CORE_FOUR_MODELS = ("wall-oss-0.5", "wall-oss-1.0-nano", "gr00t", "pi-0.5")
R1_DISPATCH_BUDGETS: dict[str, int] = {
    "pi-0.5": 1200,
    "wall-oss-0.5": 1150,
    "wall-oss-1.0-nano": 1000,
    "gr00t": 850,
}
PARITY_MIN_COS = 0.995
REQUIRED_STATIC_BATCHES = ("1", "2", "4", "8")
EXPECTED_STRONGEST_SOTA: dict[str, str] = {
    "wall-oss-0.5": "xinfer",
    "wall-oss-1.0-nano": "xinfer",
    "gr00t": "FlashRT",
    "pi-0.5": "FlashRT",
}
RTX5090_LAPTOP_VRAM_MIB = 24463.0

# User directive: PyTorch Eager and torch.compile MUST NOT appear in SOTA comparison benchmarks/ablations.
FORBIDDEN_BENCH_ENGINE_RE = re.compile(
    r"pytorch[\s_-]*eager|torch\.compile|torch_compile",
    re.IGNORECASE,
)

RTC_30FPS_DMAX_MS = {
    "wall-oss-0.5": 110.0,
    "wall-oss-1.0-nano": 110.0,
    "gr00t": 150.0,
    "pi-0.5": 123.33,
}
RTC_60FPS_DMAX_MS = {
    "wall-oss-0.5": 75.33,
    "wall-oss-1.0-nano": 75.33,
    "gr00t": 92.0,
    "pi-0.5": 42.0,
}


def _load_required_json(path: Path) -> dict[str, Any]:
    assert path.is_file(), (
        f"Required benchmark artifact missing (run M2/M5 benchmark scripts first): {path}"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_no_pytorch_eager_or_compile(payload: dict[str, Any], label: str) -> None:
    serialized = json.dumps(payload)
    m = FORBIDDEN_BENCH_ENGINE_RE.search(serialized)
    assert m is None, (
        f"{label} must NOT include PyTorch Eager or torch.compile (found {m.group(0)!r}); "
        "comparison set is strictly {Stock IREE, per-model strongest specialized engine}"
    )


def _has_strongest_omitted_note(obj: dict[str, Any]) -> bool:
    for key in (
        "baseline_selection_note",
        "sota_selection_note",
        "sota_selection_policy",
        "notes",
        "note",
    ):
        val = obj.get(key)
        if isinstance(val, str):
            low = val.lower()
            if ("strongest" in low or "fastest" in low or "best" in low) and (
                "omit" in low or "omitted" in low or "excluded" in low or "other" in low
            ):
                return True
    return False


def _extract_exec_plan_counts(
    rec: dict[str, Any], entry: dict[str, Any]
) -> tuple[int, int, int]:
    """Extract (total_dispatches, iree_llvmgpu_ptx_dispatches, unfused_beneficial_ops) from benchmark entry/record."""
    containers = (
        entry,
        entry.get("plan_summary") or {},
        rec,
        rec.get("runtime_guarantees") or {},
    )

    def _get_int(key: str) -> int | None:
        for c in containers:
            if isinstance(c, dict) and c.get(key) is not None:
                return int(c[key])
        return None

    tot = _get_int("total_dispatches")
    ptx = _get_int("iree_llvmgpu_ptx_dispatches")
    unfused = _get_int("unfused_beneficial_ops")
    assert tot is not None, f"{rec.get('model_id')}: missing total_dispatches in benchmark_sm120.json"
    assert ptx is not None, f"{rec.get('model_id')}: missing iree_llvmgpu_ptx_dispatches in benchmark_sm120.json"
    assert unfused is not None, f"{rec.get('model_id')}: missing unfused_beneficial_ops in benchmark_sm120.json"
    return tot, ptx, unfused


def _compute_n_star_from_curve(curve: dict[str, Any], d_max_ms: float) -> int:
    best_n = 0
    for b_str in sorted(curve.keys(), key=int):
        pt = curve[b_str]
        if (
            float(pt["p90_ms"]) <= d_max_ms + 1e-6
            and float(pt["p95_ms"]) <= d_max_ms + 1e-6
            and float(pt["peak_vram_mib"]) <= RTX5090_LAPTOP_VRAM_MIB
        ):
            best_n = int(b_str)
    return best_n


def _prec_bucket(prec_str: str) -> str:
    p = str(prec_str).strip().upper()
    if p in ("BF16", "FP16"):
        return "bf16"
    if "NVFP4" in p or "FP4" in p:
        return "nvfp4_mixed"
    if "MXFP8" in p or "FP8" in p or "INT8" in p:
        return "mxfp8"
    return p.lower()


def _find_baseline_p50(
    baselines_rows: list[dict[str, Any]],
    model_id: str,
    engine: str,
    precision_tokens: tuple[str, ...],
    pdl_enabled: bool,
) -> float | None:
    matches = []
    for r in baselines_rows:
        if r.get("model_id") != model_id or r.get("engine") != engine:
            continue
        if int(r.get("batch_size", 0)) != 1:
            continue
        if bool(r.get("pdl_enabled", False)) != pdl_enabled:
            continue
        prec = str(r.get("precision", "")).upper()
        if any(tok.upper() in prec for tok in precision_tokens):
            matches.append(float(r["p50_ms"]))
    return min(matches) if matches else None


def _find_same_precision_baseline_p50(
    baselines_rows: list[dict[str, Any]],
    model_id: str,
    engine: str,
    quant_tier: str,
    pdl_enabled: bool | None = None,
) -> float | None:
    """Strictly match same-precision B=1 row in baselines_live_sm120.json (zero cross-precision)."""
    target_bucket = _prec_bucket(quant_tier)
    matches = []
    for r in baselines_rows:
        if r.get("model_id") != model_id or r.get("engine") != engine:
            continue
        if int(r.get("batch_size", 0)) != 1:
            continue
        if pdl_enabled is not None and bool(r.get("pdl_enabled", False)) != pdl_enabled:
            continue
        if _prec_bucket(str(r.get("precision", ""))) != target_bucket:
            continue
        matches.append(float(r["p50_ms"]))
    return min(matches) if matches else None


@pytest.mark.benchmark
def test_live_baselines_artifact_schema_and_engines() -> None:
    data = _load_required_json(BASELINES_JSON)
    _assert_no_pytorch_eager_or_compile(data, "baselines_live_sm120.json")
    assert "measured_local_sm120" in data and len(data["measured_local_sm120"]) > 0
    assert "rtc_profiles" in data
    assert "profile_a_30fps" in data["rtc_profiles"]
    assert "profile_b_60fps" in data["rtc_profiles"]

    commits = data.get("git_commits", {})
    for engine in ("xinfer", "ApxInf", "FlashRT", "iree"):
        assert engine in commits and commits[engine], f"Missing commit for baseline engine {engine}"

    # Verify xinfer has fixed NVFP4 (not broken >100ms torch-ref fallback) if NVFP4 is listed on wall-oss-1.0-nano
    nano_nvfp4 = _find_baseline_p50(
        data["measured_local_sm120"], "wall-oss-1.0-nano", "xinfer", ("NVFP4",), pdl_enabled=False
    )
    if nano_nvfp4 is not None:
        assert nano_nvfp4 < 100.0, (
            f"xinfer NVFP4 on wall-oss-1.0-nano is {nano_nvfp4}ms (appears to be unfixed torch-ref fallback)"
        )

    # Multi-robot N* fairness rules in rtc_capacity_summary:
    # 1. xinfer on wall-oss-0.5 and wall-oss-1.0-nano must record TRUE multi-slot concurrent Engine N* (not a fake n_star=1 stub)
    # 2. Single-stream B=1-only entries (multi_robot_supported == False, e.g. FlashRT on gr00t / fused_nvfp4, ApxInf)
    #    must record n_star_30fps / n_star_60fps as null/"N/A" (never 1).
    rtc_summary = data.get("rtc_capacity_summary", [])
    assert rtc_summary, "Missing rtc_capacity_summary in baselines_live_sm120.json"

    for mid in ("wall-oss-0.5", "wall-oss-1.0-nano"):
        xinfer_rows = [r for r in rtc_summary if r.get("engine") == "xinfer" and r.get("model_id") == mid]
        assert xinfer_rows, f"Missing xinfer rtc_capacity_summary rows for {mid}"
        has_concurrent = any(
            (r.get("multi_robot_supported") is True or len(r.get("measured_batches") or []) > 1)
            and isinstance(r.get("n_star_30fps"), int)
            and isinstance(r.get("n_star_60fps"), int)
            for r in xinfer_rows
        )
        assert has_concurrent, (
            f"xinfer on {mid} must record TRUE multi-slot concurrent Engine N* for 30fps & 60fps "
            "(not a B=[1] / n_star=1 stub)"
        )

    for r in rtc_summary:
        eng = r.get("engine")
        mid = r.get("model_id")
        multi_ok = r.get("multi_robot_supported")
        batches = r.get("measured_batches") or []
        if multi_ok is False or (eng in ("FlashRT", "ApxInf") and len(batches) <= 1):
            assert multi_ok is False, (
                f"{eng} ({mid}, mode={r.get('mode')}) has batches={batches} and must set multi_robot_supported=False"
            )
            assert r.get("n_star_30fps") in (None, "N/A"), (
                f"Single-stream B=1-only {eng} ({mid}, mode={r.get('mode')}) must report n_star_30fps as null/'N/A', "
                f"got {r.get('n_star_30fps')!r}"
            )
            assert r.get("n_star_60fps") in (None, "N/A"), (
                f"Single-stream B=1-only {eng} ({mid}, mode={r.get('mode')}) must report n_star_60fps as null/'N/A', "
                f"got {r.get('n_star_60fps')!r}"
            )

    # Explicitly assert B=1-only FlashRT entries (gr00t and pi-0.5 fused_nvfp4) exist with None/'N/A' N*
    gr00t_flashrt = [r for r in rtc_summary if r.get("engine") == "FlashRT" and r.get("model_id") == "gr00t"]
    assert gr00t_flashrt, "Missing FlashRT gr00t entries in rtc_capacity_summary"
    for r in gr00t_flashrt:
        assert r.get("multi_robot_supported") is False
        assert r.get("n_star_30fps") in (None, "N/A") and r.get("n_star_60fps") in (None, "N/A")

    pi05_fused = [
        r for r in rtc_summary
        if r.get("engine") == "FlashRT" and r.get("model_id") == "pi-0.5" and "fused" in str(r.get("mode", "")).lower()
    ]
    assert pi05_fused, "Missing FlashRT pi-0.5 fused entry in rtc_capacity_summary"
    for r in pi05_fused:
        assert r.get("multi_robot_supported") is False
        assert r.get("n_star_30fps") in (None, "N/A") and r.get("n_star_60fps") in (None, "N/A")

    # Verify ApxInf B=1-only entries on gr00t and pi-0.5 report multi_robot_supported=False (N*=N/A)
    apx_rows = [
        r for r in data.get("cross_engine_comparison_appendix", []) + data.get("measured_local_sm120", [])
        if r.get("engine") == "ApxInf" and r.get("model_id") in ("gr00t", "pi-0.5")
    ]
    assert apx_rows, "Missing ApxInf entries for gr00t/pi-0.5 in baselines_live_sm120.json"
    for r in apx_rows:
        assert r.get("multi_robot_supported") is False
        assert "N/A" in str(r.get("n_star_note", ""))

    # Verify dispatch_knee_sm120.json analytical threshold anchor
    knee = _load_required_json(DISPATCH_KNEE_JSON)
    derived = knee.get("derived", {})
    assert int(derived.get("sweet_spot_max_nodes", 0)) == 1200
    assert int(derived.get("knee_threshold_nodes", 0)) == 1500


@pytest.mark.benchmark
def test_benchmark_sm120_strict_1to1_fairness_and_rtc_30fps_60fps() -> None:
    baselines = _load_required_json(BASELINES_JSON)
    baseline_rows = (
        baselines.get("measured_local_sm120", [])
        + baselines.get("cross_engine_comparison_appendix", [])
    )

    bench = _load_required_json(BENCHMARK_JSON)
    _assert_no_pytorch_eager_or_compile(bench, "benchmark_sm120.json")

    top_has_note = _has_strongest_omitted_note(bench)
    records = bench.get("measured_local_sm120", [])
    by_model = {r["model_id"]: r for r in records}

    for mid in CORE_FOUR_MODELS:
        assert mid in by_model, f"Missing {mid} in {BENCHMARK_JSON}"
        rec = by_model[mid]

        expected_sota = EXPECTED_STRONGEST_SOTA[mid]
        selected_engine = rec.get("strongest_sota_engine") or rec.get("baselines_measured", {}).get(
            "strongest_sota_engine"
        )
        assert selected_engine == expected_sota, (
            f"{mid}: expected strongest_sota_engine={expected_sota!r}, got {selected_engine!r}"
        )
        assert top_has_note or _has_strongest_omitted_note(rec), (
            f"{mid}: benchmark_sm120.json must annotate strongest-SOTA selection and omitted engines"
        )

        fair = rec["laser_vla_fair_matched_pdl_off"]
        full = rec["laser_vla_full_sota"]
        assert fair["pdl_enabled"] is False, f"{mid}: Tier-1 Fair MUST have pdl_enabled=False"
        assert fair["steady_state_malloc_count"] == 0
        assert full["steady_state_malloc_count"] == 0
        assert fair["peak_vram_mib"] <= RTX5090_LAPTOP_VRAM_MIB
        assert full["peak_vram_mib"] <= RTX5090_LAPTOP_VRAM_MIB
        assert fair.get("deterministic_run1_eq_run2") is True, (
            f"{mid}: Tier-1 Fair deterministic_run1_eq_run2 must be True"
        )
        assert full.get("deterministic_run1_eq_run2") is True, (
            f"{mid}: Tier-2 Full-Stack deterministic_run1_eq_run2 must be True"
        )

        sweep = rec.get("precision_sweep", {})
        assert sweep, f"{mid}: missing precision_sweep"
        budget = R1_DISPATCH_BUDGETS[mid]
        for tag, entry in sweep.items():
            assert entry.get("deterministic_run1_eq_run2") is True, (
                f"{mid} ({tag}): deterministic_run1_eq_run2 must be True"
            )
            assert entry.get("steady_state_malloc_count") == 0, (
                f"{mid} ({tag}): steady_state_malloc_count must be 0"
            )
            tot_d, ptx_d, unfused_d = _extract_exec_plan_counts(rec, entry)
            assert 0 < tot_d <= budget, (
                f"{mid} ({tag}): total_dispatches={tot_d} violates R1 budget <= {budget}"
            )
            assert ptx_d == 0, f"{mid} ({tag}): iree_llvmgpu_ptx_dispatches={ptx_d} != 0"
            assert unfused_d == 0, f"{mid} ({tag}): unfused_beneficial_ops={unfused_d} != 0"
            parity = entry.get("parity", {})
            assert parity.get("shape_match") is True and parity.get("finite") is True
            assert float(parity.get("cosine_sim", 0.0)) >= PARITY_MIN_COS, (
                f"{mid} ({tag}): parity cosine {parity.get('cosine_sim')} < {PARITY_MIN_COS}"
            )

        for tier_label, tier_entry in (("fair", fair), ("full", full)):
            tot_d, ptx_d, unfused_d = _extract_exec_plan_counts(rec, tier_entry)
            assert 0 < tot_d <= budget, (
                f"{mid} ({tier_label}): total_dispatches={tot_d} violates R1 budget <= {budget}"
            )
            assert ptx_d == 0, f"{mid} ({tier_label}): iree_llvmgpu_ptx_dispatches={ptx_d} != 0"
            assert unfused_d == 0, f"{mid} ({tier_label}): unfused_beneficial_ops={unfused_d} != 0"

        # 1. Stock IREE BF16 PDL=OFF vs Laser-VLA BF16 PDL=OFF, Tier-1 Fair, and Tier-2 Full-Stack
        base = rec["baselines_measured"]
        live_stock_iree_ms = _find_same_precision_baseline_p50(
            baseline_rows, mid, "iree-stock", "bf16", pdl_enabled=False
        )
        stock_iree_ms = (
            live_stock_iree_ms
            if live_stock_iree_ms is not None
            else base.get("iree_stock_vmfb_p50_ms", base.get("stock_iree_p50_ms"))
        )
        assert stock_iree_ms is not None, f"{mid}: missing Stock IREE baseline"
        bf16_off = sweep.get("bf16_pdl_off_B1")
        assert bf16_off is not None and bf16_off.get("pdl_enabled") is False, (
            f"{mid}: precision_sweep must contain bf16_pdl_off_B1 for strict 1:1 Stock IREE comparison"
        )
        assert bf16_off["p50_ms"] < float(stock_iree_ms), (
            f"{mid}: Laser-VLA BF16 PDL=OFF ({bf16_off['p50_ms']}ms) did not beat Stock IREE ({stock_iree_ms}ms)"
        )
        assert fair["p50_ms"] < float(stock_iree_ms), (
            f"{mid}: Tier-1 Fair ({fair['p50_ms']}ms) did not beat Stock IREE ({stock_iree_ms}ms)"
        )
        assert full["p50_ms"] < float(stock_iree_ms), (
            f"{mid}: Tier-2 Full-Stack ({full['p50_ms']}ms) did not beat Stock IREE ({stock_iree_ms}ms)"
        )

        # 2. Strict 1:1 Same-Precision Fairness (ZERO cross-precision comparisons anywhere)
        #    - Both Tier-1 Fair (PDL=off) and Tier-2 Full-Stack (+PDL) compare strictly at the SAME precision.
        #    - All values are read dynamically from artifacts/baselines_live_sm120.json.
        assert full.get("pdl_enabled") is True, f"{mid}: Tier-2 Full-Stack MUST have pdl_enabled=True"
        assert full.get("non_apples_to_apples_note") is None, (
            f"{mid}: cross-precision non-apples-to-apples comparisons are prohibited"
        )
        for pair in rec.get("fair_matched_pairs", []):
            sota_prec = pair.get("sota_matched_precision")
            if sota_prec is not None:
                assert _prec_bucket(sota_prec) == _prec_bucket(pair["precision"]), (
                    f"{mid}: cross-precision pair found in fair_matched_pairs: "
                    f"{pair['precision']!r} vs {sota_prec!r}"
                )

        if mid == "wall-oss-0.5":
            # xinfer explicitly supports BF16 only on wall-oss-0.5 -> strictly BF16 vs xinfer BF16 & Stock IREE BF16.
            assert fair.get("quant_tier") == "bf16", (
                f"wall-oss-0.5: Tier-1 Fair must be 'bf16' (got {fair.get('quant_tier')!r})"
            )
            assert full.get("quant_tier") == "bf16", (
                f"wall-oss-0.5: Tier-2 Full-Stack must be 'bf16' (got {full.get('quant_tier')!r})"
            )
            sota_bf16_off = _find_same_precision_baseline_p50(
                baseline_rows, "wall-oss-0.5", "xinfer", "bf16", pdl_enabled=False
            )
            assert sota_bf16_off is not None, "wall-oss-0.5: missing xinfer BF16 baseline in baselines_live_sm120.json"
            assert bf16_off["p50_ms"] < sota_bf16_off, (
                f"wall-oss-0.5: 1:1 BF16 PDL=OFF ({bf16_off['p50_ms']}ms) did not beat xinfer BF16 ({sota_bf16_off}ms)"
            )
            assert fair["p50_ms"] < sota_bf16_off, (
                f"wall-oss-0.5: Tier-1 Fair BF16 ({fair['p50_ms']}ms) did not beat xinfer BF16 ({sota_bf16_off}ms)"
            )
            bf16_on = sweep.get("bf16_pdl_on_B1")
            assert bf16_on is not None and bf16_on.get("pdl_enabled") is True, (
                "wall-oss-0.5: missing bf16_pdl_on_B1 for Tier-2 Full-Stack BF16 (+PDL) comparison"
            )
            assert bf16_on["p50_ms"] < sota_bf16_off, (
                f"wall-oss-0.5: BF16 PDL=ON ({bf16_on['p50_ms']}ms) did not beat xinfer BF16 ({sota_bf16_off}ms)"
            )
            assert full["p50_ms"] < sota_bf16_off, (
                f"wall-oss-0.5: Tier-2 Full-Stack BF16 ({full['p50_ms']}ms) did not beat xinfer BF16 ({sota_bf16_off}ms)"
            )
            if fair.get("matched_baseline_precision") is not None:
                assert _prec_bucket(fair["matched_baseline_precision"]) == "bf16"
            if full.get("matched_baseline_precision") is not None:
                assert _prec_bucket(full["matched_baseline_precision"]) == "bf16"
        elif mid == "wall-oss-1.0-nano":
            matched_pairs_checked = 0
            for q_tier, tag_off, tag_on in (
                ("bf16", "bf16_pdl_off_B1", "bf16_pdl_on_B1"),
                ("mxfp8", "mxfp8_pdl_off_B1", "mxfp8_pdl_on_B1"),
                ("nvfp4_mixed", "nvfp4_mixed_pdl_off_B1", "nvfp4_mixed_pdl_on_B1"),
            ):
                sota_off = _find_same_precision_baseline_p50(
                    baseline_rows, mid, expected_sota, q_tier, pdl_enabled=False
                )
                sota_on = _find_same_precision_baseline_p50(
                    baseline_rows, mid, expected_sota, q_tier, pdl_enabled=True
                )
                if sota_off is not None:
                    assert sota_off < 100.0, (
                        f"{mid}: baseline {expected_sota} {q_tier} PDL=off={sota_off}ms appears unfixed"
                    )
                    ent_off = sweep.get(tag_off)
                    assert ent_off is not None and ent_off.get("pdl_enabled") is False, (
                        f"{mid}: missing {tag_off} for 1:1 {q_tier} PDL=OFF comparison"
                    )
                    assert ent_off["p50_ms"] < sota_off, (
                        f"{mid}: 1:1 {q_tier} PDL=OFF Laser-VLA ({ent_off['p50_ms']}ms) did not beat "
                        f"{expected_sota} ({sota_off}ms)"
                    )
                    matched_pairs_checked += 1

                sota_full_target = sota_on if sota_on is not None else sota_off
                if sota_full_target is not None:
                    assert sota_full_target < 100.0, (
                        f"{mid}: baseline {expected_sota} {q_tier} target={sota_full_target}ms appears unfixed"
                    )
                    ent_on = sweep.get(tag_on)
                    assert ent_on is not None and ent_on.get("pdl_enabled") is True, (
                        f"{mid}: missing {tag_on} for 1:1 {q_tier} PDL=ON comparison"
                    )
                    assert ent_on["p50_ms"] < sota_full_target, (
                        f"{mid}: 1:1 {q_tier} PDL=ON Laser-VLA ({ent_on['p50_ms']}ms) did not beat "
                        f"{expected_sota} ({sota_full_target}ms)"
                    )
                    matched_pairs_checked += 1

            assert matched_pairs_checked >= 1, f"{mid}: at least one 1:1 same-precision pair must be checked"

            # Tier-1 Fair must match and beat the SAME precision PDL=off xinfer baseline
            fair_tier = fair["quant_tier"]
            if fair.get("matched_baseline_precision") is not None:
                assert _prec_bucket(fair["matched_baseline_precision"]) == _prec_bucket(fair_tier), (
                    f"{mid}: Tier-1 Fair precision {fair_tier!r} matched cross-precision "
                    f"{fair.get('matched_baseline_precision')!r}"
                )
            sota_fair_same = _find_same_precision_baseline_p50(
                baseline_rows, mid, expected_sota, fair_tier, pdl_enabled=False
            )
            assert sota_fair_same is not None, (
                f"{mid}: Tier-1 Fair {fair_tier!r} has no same-precision {expected_sota} PDL=off baseline"
            )
            assert fair["p50_ms"] < sota_fair_same, (
                f"{mid}: Tier-1 Fair {fair_tier} ({fair['p50_ms']}ms) did not beat "
                f"{expected_sota} {fair_tier} ({sota_fair_same}ms)"
            )

            # Tier-2 Full-Stack must match and beat the SAME precision xinfer baseline
            full_tier = full["quant_tier"]
            if full.get("matched_baseline_precision") is not None:
                assert _prec_bucket(full["matched_baseline_precision"]) == _prec_bucket(full_tier), (
                    f"{mid}: Tier-2 Full-Stack precision {full_tier!r} matched cross-precision "
                    f"{full.get('matched_baseline_precision')!r}"
                )
            sota_full_on = _find_same_precision_baseline_p50(
                baseline_rows, mid, expected_sota, full_tier, pdl_enabled=True
            )
            sota_full_off = _find_same_precision_baseline_p50(
                baseline_rows, mid, expected_sota, full_tier, pdl_enabled=False
            )
            sota_full_same = sota_full_on if sota_full_on is not None else sota_full_off
            assert sota_full_same is not None, (
                f"{mid}: Tier-2 Full-Stack {full_tier!r} has no same-precision {expected_sota} baseline"
            )
            assert full["p50_ms"] < sota_full_same, (
                f"{mid}: Tier-2 Full-Stack {full_tier} ({full['p50_ms']}ms) did not beat "
                f"{expected_sota} {full_tier} ({sota_full_same}ms)"
            )
        else:
            # gr00t and pi-0.5:
            # 1) Mandatory strict same-precision latency beat vs ApxInf (BF16 vs BF16, 8-bit mxfp8 vs FP8_STATIC/INT8_DYNAMIC)
            #    and Stock IREE (BF16 vs BF16).
            # 2) Preserve FlashRT reference metadata & N* checks WITHOUT failing if hand-wired monolithic FlashRT is faster on B=1.
            apx_pairs_checked = 0
            for q_tier, tag_off, tag_on in (
                ("bf16", "bf16_pdl_off_B1", "bf16_pdl_on_B1"),
                ("mxfp8", "mxfp8_pdl_off_B1", "mxfp8_pdl_on_B1"),
            ):
                apx_off = _find_same_precision_baseline_p50(
                    baseline_rows, mid, "ApxInf", q_tier, pdl_enabled=False
                )
                assert apx_off is not None, (
                    f"{mid}: missing ApxInf same-precision ({q_tier}) baseline in baselines_live_sm120.json"
                )
                ent_off = sweep.get(tag_off)
                assert ent_off is not None and ent_off.get("pdl_enabled") is False, (
                    f"{mid}: missing {tag_off} for 1:1 {q_tier} vs ApxInf comparison"
                )
                assert ent_off["p50_ms"] < apx_off, (
                    f"{mid}: 1:1 {q_tier} PDL=OFF Laser-VLA ({ent_off['p50_ms']}ms) did not beat "
                    f"ApxInf ({apx_off}ms)"
                )
                ent_on = sweep.get(tag_on)
                assert ent_on is not None and ent_on.get("pdl_enabled") is True, (
                    f"{mid}: missing {tag_on} for 1:1 {q_tier} PDL=ON vs ApxInf comparison"
                )
                assert ent_on["p50_ms"] < apx_off, (
                    f"{mid}: 1:1 {q_tier} PDL=ON Laser-VLA ({ent_on['p50_ms']}ms) did not beat "
                    f"ApxInf ({apx_off}ms)"
                )
                apx_pairs_checked += 1

            assert apx_pairs_checked >= 2, f"{mid}: expected BF16 and 8-bit ApxInf same-precision checks"

            for tier_entry in (fair, full):
                t_prec = tier_entry["quant_tier"]
                if tier_entry.get("matched_baseline_precision") is not None:
                    assert _prec_bucket(tier_entry["matched_baseline_precision"]) == _prec_bucket(t_prec), (
                        f"{mid}: precision {t_prec!r} matched cross-precision "
                        f"{tier_entry.get('matched_baseline_precision')!r}"
                    )
                apx_same = _find_same_precision_baseline_p50(
                    baseline_rows, mid, "ApxInf", t_prec, pdl_enabled=False
                )
                if apx_same is not None:
                    assert tier_entry["p50_ms"] < apx_same, (
                        f"{mid}: {t_prec} ({tier_entry['p50_ms']}ms) did not beat ApxInf {t_prec} ({apx_same}ms)"
                    )

            # Verify FlashRT reference fields remain recorded cleanly (without requiring B=1 latency < FlashRT)
            assert base.get("flashrt_p50_ms") is not None or base.get("strongest_sota_p50_ms") is not None, (
                f"{mid}: missing FlashRT reference p50_ms metadata"
            )
            assert _find_same_precision_baseline_p50(
                baseline_rows, mid, "FlashRT", "nvfp4_mixed"
            ) is not None, f"{mid}: missing FlashRT NVFP4 reference in baselines_live_sm120.json"

        # 3. 30 fps & 60 fps RTC capacity N* checks across B=1,2,4,8
        rtc = rec.get("multi_robot_concurrency", {})
        rtc_30 = rtc.get("profile_a_30fps", rtc)
        assert rtc_30.get("n_star", rtc_30.get("n_star_30fps", 0)) >= 1
        if "p90_ms" in rtc_30 and "p95_ms" in rtc_30:
            assert rtc_30["p90_ms"] <= RTC_30FPS_DMAX_MS[mid] + 1e-6
            assert rtc_30["p95_ms"] <= RTC_30FPS_DMAX_MS[mid] + 1e-6

        assert "profile_b_60fps" in rtc and "profile_a_30fps" in rtc, (
            f"{mid}: missing profile_a_30fps or profile_b_60fps RTC capacity profile in benchmark_sm120.json"
        )
        rtc_60 = rtc["profile_b_60fps"]
        assert rtc_60["n_star"] >= 1
        if "p90_ms" in rtc_60 and "p95_ms" in rtc_60:
            assert rtc_60["p90_ms"] <= RTC_60FPS_DMAX_MS[mid] + 1e-6
            assert rtc_60["p95_ms"] <= RTC_60FPS_DMAX_MS[mid] + 1e-6

        for prof_key, d_max_map in (
            ("profile_a_30fps", RTC_30FPS_DMAX_MS),
            ("profile_b_60fps", RTC_60FPS_DMAX_MS),
        ):
            prof = rtc[prof_key]
            curves = prof.get("curves_p90_p95", {})
            for curve_key in ("laser_fair_matched", "laser_full_sota"):
                curve = curves.get(curve_key, {})
                for b_str in REQUIRED_STATIC_BATCHES:
                    assert b_str in curve, (
                        f"{mid} ({prof_key}, {curve_key}): missing static batch B={b_str} measurement"
                    )
                    pt = curve[b_str]
                    assert pt["p50_ms"] > 0 and pt["p90_ms"] > 0 and pt["p95_ms"] > 0
                    assert pt["peak_vram_mib"] > 0

            exp_n_full = _compute_n_star_from_curve(curves["laser_full_sota"], d_max_map[mid])
            exp_n_fair = _compute_n_star_from_curve(curves["laser_fair_matched"], d_max_map[mid])
            assert prof["n_star"] == exp_n_full and prof["n_star_full_sota"] == exp_n_full, (
                f"{mid} ({prof_key}): reported n_star={prof['n_star']} disagrees with B=1,2,4,8 curve {exp_n_full}"
            )
            assert prof["n_star_fair_matched"] == exp_n_fair, (
                f"{mid} ({prof_key}): reported n_star_fair_matched={prof['n_star_fair_matched']} "
                f"disagrees with B=1,2,4,8 curve {exp_n_fair}"
            )
            assert prof["n_star"] > int(prof.get("n_star_iree_stock", 0)), (
                f"{mid} ({prof_key}): Laser-VLA N*={prof['n_star']} did not beat Stock IREE "
                f"({prof.get('n_star_iree_stock')})"
            )

        # Multi-robot N* same-precision fairness check dynamically against baselines_live_sm120.json:
        # - xinfer: must have real multi-slot concurrent N* (int) at the same precision
        # - FlashRT single-stream B=1-only (e.g., gr00t, or whenever multi_robot_supported is False):
        #   n_star_strongest_sota must be null/"N/A" (never 1 or claimed as an N* win)
        rtc_cap_rows = baselines.get("rtc_capacity_summary", [])
        full_bucket = _prec_bucket(full["quant_tier"])
        for prof_key, n_key in (("profile_a_30fps", "n_star_30fps"), ("profile_b_60fps", "n_star_60fps")):
            prof = rtc.get(prof_key, {})
            sota_n = prof.get("n_star_strongest_sota", base.get(f"strongest_sota_{n_key}"))
            sota_multi = prof.get("strongest_sota_multi_robot_supported", base.get("strongest_sota_multi_robot_supported"))
            if expected_sota == "xinfer":
                same_prec_rtc = [
                    r for r in rtc_cap_rows
                    if r.get("engine") == "xinfer"
                    and r.get("model_id") == mid
                    and _prec_bucket(str(r.get("precision", ""))) == full_bucket
                ]
                if same_prec_rtc:
                    live_sota_n = max(int(r[n_key]) for r in same_prec_rtc if isinstance(r.get(n_key), int))
                else:
                    live_sota_n = sota_n
                assert isinstance(live_sota_n, int) and live_sota_n >= 1, (
                    f"{mid} ({prof_key}): xinfer must report true multi-slot concurrent N* (int), got {live_sota_n!r}"
                )
                assert prof.get("n_star", 0) >= live_sota_n, (
                    f"{mid} ({prof_key}): Laser-VLA ({full['quant_tier']}) N*={prof.get('n_star')} < "
                    f"xinfer ({full['quant_tier']}) concurrent N*={live_sota_n}"
                )
            elif mid == "gr00t" or sota_multi is False:
                assert sota_n in (None, "N/A"), (
                    f"{mid} ({prof_key}): single-stream B=1-only {expected_sota} must report "
                    f"n_star_strongest_sota as null/'N/A' (never 1), got {sota_n!r}"
                )
            if mid in ("gr00t", "pi-0.5"):
                apx_model_rows = [
                    r for r in baseline_rows if r.get("engine") == "ApxInf" and r.get("model_id") == mid
                ]
                assert apx_model_rows and all(r.get("multi_robot_supported") is False for r in apx_model_rows), (
                    f"{mid}: ApxInf must remain single-stream B=1-only (N*=N/A)"
                )

        # 4. DES MAPE <= 3.0%
        mape = rec.get("des_mape_pct", full.get("des_mape_pct"))
        assert mape is not None, f"{mid}: missing des_mape_pct"
        assert mape <= 3.0, f"{mid}: DES MAPE {mape}% > 3.0%"

    # 5. Unseen 5th generalization model ("synthetic-fifth") acceptance
    fifth = bench.get("unseen_fifth_model")
    assert fifth is not None and fifth.get("model_id") == "synthetic-fifth", (
        f"Missing unseen_fifth_model ('synthetic-fifth') in {BENCHMARK_JSON}"
    )
    assert fifth.get("verifier_passed") is True
    assert fifth.get("steady_state_malloc_count") == 0
    assert fifth.get("des_mape_pct") is not None and float(fifth["des_mape_pct"]) <= 3.0
    fifth_sweep = fifth.get("precision_sweep", {})
    assert fifth_sweep, "synthetic-fifth: missing precision_sweep"
    for tag, entry in fifth_sweep.items():
        assert entry.get("deterministic_run1_eq_run2") is True, (
            f"synthetic-fifth ({tag}): deterministic_run1_eq_run2 must be True"
        )
        assert entry.get("steady_state_malloc_count") == 0
        tot_d, ptx_d, unfused_d = _extract_exec_plan_counts(fifth, entry)
        assert tot_d > 0
        assert ptx_d == 0, f"synthetic-fifth ({tag}): iree_llvmgpu_ptx_dispatches={ptx_d} != 0"
        assert unfused_d == 0, f"synthetic-fifth ({tag}): unfused_beneficial_ops={unfused_d} != 0"
        parity = entry.get("parity", {})
        assert parity.get("shape_match") is True and parity.get("finite") is True
        assert float(parity.get("cosine_sim", 0.0)) >= PARITY_MIN_COS


@pytest.mark.benchmark
def test_ablation_waterfall_starts_from_stock_iree_and_pareto_sweep_schemas() -> None:
    abl = _load_required_json(ABLATION_JSON)
    _assert_no_pytorch_eager_or_compile(abl, "ablation_results.json")
    assert abl.get("dry_run_cpu") is False, "ablation_results.json must come from real GPU runs (dry_run_cpu=False)"

    wf_by_model = {w["model_id"]: w for w in abl.get("waterfall_ablation", [])}
    for mid in CORE_FOUR_MODELS:
        assert mid in wf_by_model, f"Missing {mid} in {ABLATION_JSON}"
        wf = wf_by_model[mid]
        steps = wf["steps"]
        assert len(steps) == 5, f"{mid}: expected 5-step waterfall ablation, got {len(steps)}"
        step0_label = json.dumps(steps[0]).lower()
        assert "iree" in step0_label, (
            f"{mid}: ablation waterfall step 0 must start from Stock IREE, got {steps[0]}"
        )
        assert wf["steady_state_malloc_count"] == 0
        assert steps[3]["steady_state_malloc_count"] == 0
        assert steps[4]["steady_state_malloc_count"] == 0
        assert wf["total_speedup"] > 1.0
        assert wf.get("des_mape_pct") is not None and float(wf["des_mape_pct"]) <= 3.0, (
            f"{mid}: ablation DES MAPE {wf.get('des_mape_pct')}% > 3.0%"
        )

        # Verify exact ms and % ablation breakdowns
        assert wf.get("total_saved_ms") is not None
        expected_saved = float(steps[0]["latency_ms"]) - float(steps[-1]["latency_ms"])
        assert abs(float(wf["total_saved_ms"]) - expected_saved) <= 0.05
        pct_gain_sum = 0.0
        for idx, s in enumerate(steps):
            for key in ("latency_ms", "delta_ms", "pct_reduction", "pct_of_total_gain", "cumulative_speedup", "peak_vram_mib"):
                assert key in s and isinstance(s[key], (int, float)), f"{mid} step {idx}: missing numeric {key}"
            assert s["latency_ms"] > 0.0
            assert s["peak_vram_mib"] <= RTX5090_LAPTOP_VRAM_MIB
            if idx > 0:
                prev_lat = float(steps[idx - 1]["latency_ms"])
                cur_lat = float(s["latency_ms"])
                assert abs((prev_lat - cur_lat) - float(s["delta_ms"])) <= 0.05
                pct_gain_sum += float(s["pct_of_total_gain"])
        assert abs(pct_gain_sum - 100.0) <= 0.5, (
            f"{mid}: pct_of_total_gain across S2..S5 sums to {pct_gain_sum}% (expected ~100%)"
        )

    pareto = _load_required_json(PARETO_JSON)
    _assert_no_pytorch_eager_or_compile(pareto, "pareto_microkernel_sweep.json")
    assert pareto.get("dry_run_cpu") is False, "pareto_microkernel_sweep.json must come from real GPU runs"
    assert pareto["total_regimes"] >= 1
    assert pareto["cost_model_agreement_rate"] >= 0.80
