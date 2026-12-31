"""Black-box acceptance & negative-case tests for the Laser-VLA model-agnostic gate."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "verify_model_agnostic.py"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import verify_model_agnostic as vma  # noqa: E402


def _make_minimal_clean_repo(base: Path) -> Path:
    """Create a minimal synthetic repo layout satisfying all 9 scanned paths."""
    for rel in vma.SCANNED_REL_DIRS:
        target = base / rel
        if rel.endswith((".py", ".cpp", ".h")):
            target.parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith(".py"):
                target.write_text("def clean_helper(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
            else:
                target.write_text("int clean_fn(int x) { return x + 1; }\n", encoding="utf-8")
        else:
            target.mkdir(parents=True, exist_ok=True)
            (target / "clean.cpp").write_text("int ok() { return 0; }\n", encoding="utf-8")
    return base


def test_real_repo_passes_full_9_path_scan() -> None:
    assert len(vma.SCANNED_REL_DIRS) == 9, f"Expected 9 scanned paths, got {len(vma.SCANNED_REL_DIRS)}"
    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"verify_model_agnostic.py failed:\n{proc.stdout}\n{proc.stderr}"
    assert "MODEL-AGNOSTIC GATE PASSED (full scan across 9 paths)." in proc.stdout


@pytest.mark.parametrize(
    "token",
    [
        "wall_oss",
        "wall-oss-0.5",
        "gr00t",
        "pi05",
        "pi-0.5",
        "siglip",
        "gemma",
        "qwen3.5",
        "cosmos",
        "deepstack",
    ],
)
def test_negative_injected_model_token_fails_in_cpp(tmp_path: Path, token: str) -> None:
    repo = _make_minimal_clean_repo(tmp_path / "repo")
    bad_file = repo / "laser_vla/csrc" / "injected_bad.cpp"
    bad_file.write_text(f'// bad heuristic for {token}\nint dispatch() {{ return 1; }}\n', encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--root", str(repo)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, f"Expected failure for injected token {token!r}, got 0"
    assert "forbidden_token" in proc.stdout


def test_negative_injected_model_filename_fails(tmp_path: Path) -> None:
    repo = _make_minimal_clean_repo(tmp_path / "repo")
    bad_path = repo / "compiler/src/iree/compiler/Dialect/LaserVLA" / "gr00t_pass.cpp"
    bad_path.write_text("int clean() { return 0; }\n", encoding="utf-8")

    violations = vma.scan_repository(repo, allow_partial=False)
    assert any(v.kind == "forbidden_filename" for v in violations)


@pytest.mark.parametrize(
    "bad_py_src",
    [
        'def pick(model_name: str) -> int:\n    if model_name == "custom_vla":\n        return 1\n    return 0\n',
        'def pick(arch: str) -> int:\n    match arch:\n        case "dual_flow":\n            return 2\n        case _:\n            return 0\n',
    ],
)
def test_negative_injected_python_dispatch_branch_fails(tmp_path: Path, bad_py_src: str) -> None:
    repo = _make_minimal_clean_repo(tmp_path / "repo")
    (repo / "laser_vla/scripts" / "export_vla_mlir.py").write_text(bad_py_src, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--root", str(repo)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "forbidden_branch" in proc.stdout


def test_negative_missing_scanned_path_fails_without_allow_partial(tmp_path: Path) -> None:
    repo = _make_minimal_clean_repo(tmp_path / "repo")
    shutil.rmtree(repo / "laser_vla/csrc")

    violations = vma.scan_repository(repo, allow_partial=False)
    assert any(v.kind == "missing_dir" and v.path == "laser_vla/csrc" for v in violations)
