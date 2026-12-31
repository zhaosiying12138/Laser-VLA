#!/usr/bin/env python3
"""Automated AST + regex model-agnostic gate for Laser-VLA C++ IREE compiler, runtime, and HAL."""

from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path

SCANNED_REL_DIRS: tuple[str, ...] = (
    "compiler/src/iree/compiler/Dialect/LaserVLA",
    "compiler/src/iree/compiler/Pipelines",
    "compiler/src/iree/compiler/Tools",
    "runtime/src/iree/hal/drivers/cuda/laser_vla",
    "tools/laser_vla_opt",
    "tools/laser_vla_run",
    "laser_vla/csrc",
    "laser_vla/scripts/export_vla_mlir.py",
    "laser_vla/python/laser_vla_models/common.py",
)

FORBIDDEN_MODEL_RE = re.compile(
    r"(?:^|[^a-z0-9])("
    r"wall[-_]?oss|walloss|gr00t|groot|pi[-_.]?0\.?5|pi05|nano|cosmos|"
    r"siglip|gemma|qwen2[-_.]?5|qwen3[-_.]?5|paligemma|deepstack|vlln|vlsa|mot_opt"
    r")(?:$|[^a-z0-9])",
    re.IGNORECASE,
)

FORBIDDEN_BRANCH_KEYS: frozenset[str] = frozenset(
    {"model_name", "arch", "model_type", "checkpoint"}
)

SCANNABLE_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".pyi", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh", ".mlir", ".td"}
)


@dataclass(frozen=True)
class Violation:
    kind: str  # "missing_dir" | "forbidden_token" | "forbidden_filename" | "forbidden_branch"
    path: str
    line: int
    detail: str


def _extract_target_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name) and node.id in FORBIDDEN_BRANCH_KEYS:
        return node.id
    if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_BRANCH_KEYS:
        return node.attr
    return None


def _contains_str_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_contains_str_literal(elt) for elt in node.elts)
    return False


def _pattern_has_str_literal(pat: ast.pattern) -> bool:
    if isinstance(pat, ast.MatchValue) and isinstance(pat.value, ast.Constant):
        return isinstance(pat.value.value, str)
    if isinstance(pat, ast.MatchOr):
        return any(_pattern_has_str_literal(p) for p in pat.patterns)
    if isinstance(pat, ast.MatchAs) and pat.pattern is not None:
        return _pattern_has_str_literal(pat.pattern)
    return False


def _find_forbidden_branches(tree: ast.AST, rel_path: str) -> list[Violation]:
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Compare):
                    operands = [sub.left, *sub.comparators]
                    keys = [k for op in operands if (k := _extract_target_key(op)) is not None]
                    has_str = any(_contains_str_literal(op) for op in operands)
                    if keys and has_str:
                        violations.append(
                            Violation(
                                kind="forbidden_branch",
                                path=rel_path,
                                line=getattr(sub, "lineno", node.lineno),
                                detail=f"ast.If compares {keys[0]} against string literal",
                            )
                        )
        elif isinstance(node, ast.Match):
            key = _extract_target_key(node.subject)
            if key is not None and any(
                _pattern_has_str_literal(case.pattern) for case in node.cases
            ):
                violations.append(
                    Violation(
                        kind="forbidden_branch",
                        path=rel_path,
                        line=node.lineno,
                        detail=f"ast.Match dispatches on {key} against string literal",
                    )
                )
    return violations


def scan_repository(
    repo_root: Path,
    allow_partial: bool = False,
) -> list[Violation]:
    violations: list[Violation] = []

    for rel_entry in SCANNED_REL_DIRS:
        target = repo_root / rel_entry
        if target.is_dir():
            candidates = sorted(target.rglob("*"))
        elif target.is_file():
            candidates = [target]
        else:
            if not allow_partial:
                violations.append(
                    Violation(
                        kind="missing_dir",
                        path=rel_entry,
                        line=0,
                        detail=f"Required model-agnostic path missing: {target}",
                    )
                )
            continue

        for path in candidates:
            if "__pycache__" in path.parts or not path.is_file():
                continue
            rel_path = str(path.relative_to(repo_root))

            fn_match = FORBIDDEN_MODEL_RE.search(path.name)
            if fn_match:
                violations.append(
                    Violation(
                        kind="forbidden_filename",
                        path=rel_path,
                        line=0,
                        detail=f"Forbidden model token {fn_match.group(1)!r} in filename",
                    )
                )

            if path.suffix.lower() not in SCANNABLE_EXTENSIONS:
                continue

            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                match = FORBIDDEN_MODEL_RE.search(line)
                if match:
                    violations.append(
                        Violation(
                            kind="forbidden_token",
                            path=rel_path,
                            line=lineno,
                            detail=f"Forbidden model token {match.group(1)!r}",
                        )
                    )

            if path.suffix.lower() == ".py":
                try:
                    tree = ast.parse(text, filename=rel_path)
                except SyntaxError as exc:
                    violations.append(
                        Violation(
                            kind="syntax_error",
                            path=rel_path,
                            line=exc.lineno or 0,
                            detail=f"Failed to parse Python AST: {exc.msg}",
                        )
                    )
                    continue
                violations.extend(_find_forbidden_branches(tree, rel_path))

    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Laser-VLA model-agnostic compiler gate.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Skip missing directories cleanly (for early milestone checks).",
    )
    args = parser.parse_args(argv)

    violations = scan_repository(args.root.resolve(), allow_partial=args.allow_partial)
    if violations:
        print(f"MODEL-AGNOSTIC GATE FAILED ({len(violations)} violation(s)):")
        for v in violations:
            loc = f"{v.path}:{v.line}" if v.line > 0 else v.path
            print(f"  [{v.kind}] {loc} -> {v.detail}")
        return 1

    mode = "partial" if args.allow_partial else "full"
    print(f"MODEL-AGNOSTIC GATE PASSED ({mode} scan across {len(SCANNED_REL_DIRS)} paths).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
