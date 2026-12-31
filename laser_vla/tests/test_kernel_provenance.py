"""Black-box acceptance tests for cross-framework kernel provenance & attribution."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "csrc" / "third_party_attr" / "MANIFEST.json"
IREE_COMPILE = REPO_ROOT / "build" / "iree" / "tools" / "iree-compile"
LASER_VLA_OPT = REPO_ROOT / "build" / "iree" / "tools" / "laser_vla_opt" / "laser-vla-opt"
SAMPLE_LINALG_MLIR = REPO_ROOT / "artifacts" / "mlir" / "synthetic_fifth_compact_B1.linalg.mlir"

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
PLACEHOLDER_COMMITS = {"upstream-main", "main", "head", "tbd", "todo", "unknown", "placeholder", ""}

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from verify_model_agnostic import FORBIDDEN_MODEL_RE  # noqa: E402


def _load_manifest() -> list[dict]:
    assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kernels = data.get("kernels", [])
    assert len(kernels) >= 11, f"Expected >= 11 manifest entries, found {len(kernels)}"
    return kernels


def _parse_attribution_lines(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[:120]
    parsed: list[dict[str, str]] = []
    for line in lines:
        if "ATTRIBUTION:" not in line:
            continue
        body = line.split("ATTRIBUTION:", 1)[1].strip()
        kv: dict[str, str] = {}
        for tok in body.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        parsed.append(kv)
    return parsed


def test_manifest_commits_are_real_and_non_placeholder() -> None:
    kernels = _load_manifest()
    seen_ids: set[str] = set()
    for entry in kernels:
        kid = entry["kernel_id"]
        assert kid not in seen_ids, f"Duplicate kernel_id in MANIFEST.json: {kid}"
        seen_ids.add(kid)

        commit = entry["commit_or_version"]
        assert commit.lower() not in PLACEHOLDER_COMMITS, f"Placeholder commit in {kid}: {commit!r}"

        origin_kind = entry["origin_kind"]
        if origin_kind in ("reused_kernel", "adapted_pattern", "iree_stock"):
            assert HEX40_RE.match(commit), (
                f"Entry {kid} ({origin_kind}) must have a 40-hex git commit, got {commit!r}"
            )


def test_cuda_and_cpp_files_have_matching_attribution_headers_in_first_120_lines() -> None:
    kernels = _load_manifest()
    for entry in kernels:
        local_file = entry.get("local_file")
        if not local_file:
            continue
        cu_path = REPO_ROOT / local_file
        assert cu_path.is_file(), f"Missing local_file for {entry['kernel_id']}: {cu_path}"
        assert cu_path.suffix in (".cu", ".cuh", ".cpp", ".cc", ".h")

        first_120 = "\n".join(cu_path.read_text(encoding="utf-8", errors="replace").splitlines()[:120])
        assert not FORBIDDEN_MODEL_RE.search(first_120), (
            f"Forbidden model token found in header of {local_file}"
        )

        attrs = _parse_attribution_lines(cu_path)
        assert attrs, f"No // ATTRIBUTION: header in first 120 lines of {local_file}"

        matched = any(
            a.get("source_repo") == entry["source_repo"]
            and a.get("commit") == entry["commit_or_version"]
            and (a.get("file", "") in entry["source_file"] or entry["source_file"] in a.get("file", ""))
            and (a.get("symbol", "") in entry["original_symbol"] or entry["original_symbol"] in a.get("symbol", ""))
            and (a.get("license", "") in entry["license"] or entry["license"] in a.get("license", ""))
            for a in attrs
        )
        assert matched, (
            f"No // ATTRIBUTION: header in {local_file} matched MANIFEST entry {entry['kernel_id']}"
        )


def test_iree_compile_execution_plan_emits_matching_provenance(tmp_path: Path) -> None:
    assert IREE_COMPILE.is_file(), f"Missing iree-compile at {IREE_COMPILE}"
    assert SAMPLE_LINALG_MLIR.is_file(), f"Missing sample MLIR at {SAMPLE_LINALG_MLIR}"

    plan_path = tmp_path / "execution_plan.json"
    hal_out = tmp_path / "hal.mlir"
    proc = subprocess.run(
        [
            str(IREE_COMPILE),
            str(SAMPLE_LINALG_MLIR),
            "--iree-hal-target-device=cuda",
            "--iree-cuda-target=sm_120",
            "--iree-laser-vla-enable",
            f"--iree-laser-vla-plan-out={plan_path}",
            "--compile-to=hal",
            "-o",
            str(hal_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"iree-compile failed:\n{proc.stderr}"
    assert plan_path.is_file(), "ExecutionPlan JSON was not emitted by iree-compile"

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    prov_list = plan.get("kernel_provenance", [])
    assert len(prov_list) >= 3, f"Expected >= 3 provenance entries in ExecutionPlan, got {len(prov_list)}"

    manifest_by_id = {k["kernel_id"]: k for k in _load_manifest()}
    matched_manifest_ids = 0
    for p in prov_list:
        kid = p["kernel_id"]
        if kid in manifest_by_id:
            m = manifest_by_id[kid]
            assert p["commit_or_version"] == m["commit_or_version"], (
                f"Commit mismatch for {kid}: plan={p['commit_or_version']} vs manifest={m['commit_or_version']}"
            )
            assert p["origin_kind"] == m["origin_kind"]
            assert m["license"] in p["license"] or p["license"] in m["license"]
            matched_manifest_ids += 1
        elif kid == "cublaslt_bf16_tc":
            assert p["origin_kind"] == "vendor_library"
        else:
            pytest.fail(f"Unregistered kernel_id in ExecutionPlan: {kid}")

    assert matched_manifest_ids >= 2, "ExecutionPlan must reference manifest-tracked kernels"


def test_laser_vla_opt_lower_hal_emits_provenance(tmp_path: Path) -> None:
    assert LASER_VLA_OPT.is_file(), f"Missing laser-vla-opt at {LASER_VLA_OPT}"
    plan_path = tmp_path / "opt_plan.json"
    out_mlir = tmp_path / "out.mlir"
    proc = subprocess.run(
        [
            str(LASER_VLA_OPT),
            str(SAMPLE_LINALG_MLIR),
            "--laser-vla-structure-lift",
            "--laser-vla-licm",
            "--laser-vla-stage-fusion",
            "--laser-vla-quant-domain",
            "--laser-vla-kernel-search",
            "--laser-vla-outer-des-planner",
            "--laser-vla-formal-verifier",
            f"--laser-vla-lower-hal=plan-out={plan_path}",
            "-o",
            str(out_mlir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"laser-vla-opt failed:\n{proc.stderr}"
    assert plan_path.is_file()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert len(plan.get("kernel_provenance", [])) >= 3
