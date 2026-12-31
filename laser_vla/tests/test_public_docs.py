"""Public documentation, benchmark comparisons and SVG assets."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "laser_vla" / "assets"

REQUIRED_DOCS = (
    "README.md",
    "README_zh.md",
)

DELETED_PHASE1_PACKAGES = (
    "laser_vla_core",
    "laser_vla_capture",
    "laser_vla_mlir",
    "laser_vla_planner",
    "laser_vla_runtime",
)

FORBIDDEN_BENCH_DOC_RE = re.compile(
    r"pytorch[\s_-]*eager|torch\.compile|torch_compile",
    re.IGNORECASE,
)

FORBIDDEN_DEV_DIARY_RE = re.compile(
    r"\bIter(?:ation)?[\s_-]*[1-9]\b"
    r"|\bExtractCudaDevicePtr\b"
    r"|\bElideDeviceQueueBarrierOp\b"
    r"|\b352[\s_-]*execs\b"
    r"|@__hoisted_tensor",
    re.IGNORECASE,
)

STRONGEST_EN_RE = re.compile(r"\b(strongest|fastest|best)\b", re.IGNORECASE)
OMITTED_EN_RE = re.compile(r"\b(omit|omitted|excluded|unlisted)\b", re.IGNORECASE)
STRONGEST_ZH_RE = re.compile(r"(最强|最快|最优)")
OMITTED_ZH_RE = re.compile(r"(省略|未列出|不展示|略去|排除)")
BF16_ONLY_RE = re.compile(r"bf16[-_\s]*only|仅\s*bf16|仅支持\s*bf16", re.IGNORECASE)
GENERALITY_MONOLITHIC_EN_RE = re.compile(r"generality.*monolithic|monolithic\s+hardwiring", re.IGNORECASE | re.DOTALL)
GENERALITY_MONOLITHIC_ZH_RE = re.compile(r"通用编译器泛化能力.*逐模型硬连线单体|逐模型硬连线单体", re.DOTALL)
NA_SINGLE_STREAM_EN_RE = re.compile(r"N/A\s*\(single-stream\s*B=1", re.IGNORECASE)
NA_SINGLE_STREAM_ZH_RE = re.compile(r"N/A\s*[（(]\s*仅单路\s*B=1")
FALSE_NSTAR_WIN_FLASHRT_RE = re.compile(
    r"(?:N\*|multi-?robot\s+capacity|并发容量)[^.\n。]{0,60}(?:beats?|outperforms?|exceeds?|超越|领先|击败)[^.\n。]{0,40}FlashRT",
    re.IGNORECASE,
)
FORBIDDEN_CROSS_PRECISION_RE = re.compile(
    r"非\s*1:1|non-1:1|非同精度"
    r"|wall05_(?:mxfp8|nvfp4)|wall_oss_05_(?:mxfp8|nvfp4)"
    r"|(?:MXFP8|NVFP4)[^|\n<]{0,35}(?:vs\.?|speedup|faster|加速)[^|\n<]{0,35}xinfer\s*BF16",
    re.IGNORECASE,
)
FORBIDDEN_SM120_TMEM_CLAIM_RE = re.compile(
    r"(?:^|[\s(>])SM120[^.\n;；]{0,50}(?:uses?|has|with|使用|具备|采用)\s*(?:TMEM|tcgen05)",
    re.IGNORECASE,
)


@pytest.mark.docs
def test_bilingual_docs_reflect_cpp_iree_stack() -> None:
    for rel in REQUIRED_DOCS:
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing required documentation file: {p}"

    readme_en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    readme_zh = (REPO_ROOT / "README_zh.md").read_text(encoding="utf-8")

    # Cross-links between bilingual READMEs
    assert "README_zh.md" in readme_en
    assert "README.md" in readme_zh

    for name, text in (("README.md", readme_en), ("README_zh.md", readme_zh)):
        for tool in ("iree-compile", "laser-vla-opt", "laser-vla-run"):
            assert tool in text, f"{name} must document C++ IREE tool {tool!r}"
        for old_pkg in DELETED_PHASE1_PACKAGES:
            assert old_pkg not in text, (
                f"{name} still references deleted Phase-1 package {old_pkg!r}"
            )

    # Explicit annotation explaining per-model strongest specialized SOTA selection + omitted others
    results = REPO_ROOT / "laser_vla" / "artifacts" / "benchmark_sm120.json"
    rows = json.loads(results.read_text(encoding="utf-8"))["measured_local_sm120"]
    baseline = {row["model_id"]: row["baselines_measured"] for row in rows}
    assert STRONGEST_EN_RE.search(readme_en) and OMITTED_EN_RE.search(readme_en), (
        "README.md must explain that each model compares against Stock IREE + its single strongest "
        "specialized SOTA engine and other specialized engines' metrics on that model are omitted"
    )
    for zh_name, zh_text in (
        ("README_zh.md", readme_zh),
    ):
        assert (STRONGEST_ZH_RE.search(zh_text) or STRONGEST_EN_RE.search(zh_text)) and (
            OMITTED_ZH_RE.search(zh_text) or OMITTED_EN_RE.search(zh_text)
        ), (
            f"{zh_name} must explain per-model strongest SOTA baseline selection and that other "
            "specialized engines' metrics on that model are omitted"
        )

    # Strict 1:1 same-precision fairness in BOTH Tier-1 & Tier-2 + xinfer BF16-only annotation on wall-oss-0.5
    # + ApxInf comparison on gr00t & pi-0.5 + Compiler Generality vs Hand-Wired Monolithic Engine framing
    for name, text in (
        ("README.md", readme_en),
        ("README_zh.md", readme_zh),
    ):
        assert "xinfer" in text and "FlashRT" in text and "ApxInf" in text, (
            f"{name} must name Stock IREE, xinfer, FlashRT, and ApxInf baselines"
        )
        for model_id in ("gr00t", "pi-0.5"):
            record = baseline[model_id]
            stock = record["iree_stock_vmfb_p50_ms"]
            apxinf = record["apxinf_bf16_p50_ms"]
            assert f"| `{model_id}` | {stock:.2f} | {apxinf:.2f} |" in text, (
                f"{name} must report matching Stock IREE and ApxInf BF16 medians for {model_id}"
            )
        linked = set(re.findall(r"\]\((laser_vla/assets/[^)]+\.svg)\)", text))
        assert len(linked) >= 9, f"{name} must reference the architecture and benchmark figures"
        for asset in linked:
            assert (REPO_ROOT / asset).is_file(), f"{name} is missing {asset}"
        assert "GPL-3.0-or-later" in text
        assert (GENERALITY_MONOLITHIC_EN_RE.search(text) or GENERALITY_MONOLITHIC_ZH_RE.search(text)), (
            f"{name} must articulate the Compiler Generality vs Hand-Wired Monolithic Engine tradeoff"
        )
        assert "PDL" in text, f"{name} must explicitly separate Tier-1 (PDL=OFF) vs Tier-2 (+PDL)"
        assert BF16_ONLY_RE.search(text), (
            f"{name} must explicitly annotate xinfer BF16-only on wall-oss-0.5 (strict same-precision BF16 vs BF16)"
        )
        assert "WallOSS05.from_checkpoint" in text, (
            f"{name} must cite code-verified WallOSS05.from_checkpoint BF16-only restriction on wall-oss-0.5"
        )
        assert "2610.24349" in text, f"{name} must cite FlashRT-PAI arXiv:2610.24349"
        assert "mma.sync.aligned.kind::mxf4nvf4.block_scale" in text, (
            f"{name} must specify SM120 warp-level mma.sync.aligned.kind::mxf4nvf4.block_scale (no TMEM)"
        )
        assert "ThorInfer" in text, f"{name} must cover SM100/SM110 ThorInfer non-portability vs SM120"

    # Multi-robot N* fairness in docs: single-stream B=1-only engines (FlashRT/ApxInf) must be annotated
    # as N/A (single-stream B=1) / N/A（仅单路 B=1）and docs must NEVER claim N* beats FlashRT.
    assert NA_SINGLE_STREAM_EN_RE.search(readme_en), (
        "README.md must annotate single-stream B=1-only engines as 'N/A (single-stream B=1...)'"
    )
    for zh_name, zh_text in (
        ("README_zh.md", readme_zh),
    ):
        assert NA_SINGLE_STREAM_ZH_RE.search(zh_text) or NA_SINGLE_STREAM_EN_RE.search(zh_text), (
            f"{zh_name} must annotate single-stream B=1-only engines as 'N/A（仅单路 B=1...)'"
        )
    for rel in REQUIRED_DOCS:
        doc_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        win_m = FALSE_NSTAR_WIN_FLASHRT_RE.search(doc_text)
        assert win_m is None, (
            f"{rel} must NOT claim N* beats FlashRT (found {win_m.group(0)!r}); "
            "single-stream B=1-only engines report N/A"
        )

    for rel in REQUIRED_DOCS:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m = FORBIDDEN_BENCH_DOC_RE.search(text)
        assert m is None, (
            f"{rel} must NOT include {m.group(0)!r}; comparison set per model is strictly "
            "{Stock IREE, strongest specialized engine in {xinfer, ApxInf, FlashRT}}"
        )
        diary_m = FORBIDDEN_DEV_DIARY_RE.search(text)
        assert diary_m is None, (
            f"{rel} must NOT include chronological dev-diary / iteration token {diary_m.group(0)!r}; "
            "all docs must present strictly the finalized end-state architecture"
        )
        cross_m = FORBIDDEN_CROSS_PRECISION_RE.search(text)
        assert cross_m is None, (
            f"{rel} must NOT include cross-precision comparison {cross_m.group(0)!r}; "
            "both Tier-1 and Tier-2 must be strictly same-precision"
        )
        sm120_m = FORBIDDEN_SM120_TMEM_CLAIM_RE.search(text)
        assert sm120_m is None, (
            f"{rel} must NOT claim SM120 uses TMEM or tcgen05 ({sm120_m.group(0)!r})"
        )


@pytest.mark.docs
def test_all_svg_assets_parse_as_valid_xml_and_exclude_forbidden_baselines() -> None:
    svgs = sorted(ASSETS_DIR.glob("*.svg"))
    assert len(svgs) >= 6, f"Expected >= 6 SVG assets in {ASSETS_DIR}, found {len(svgs)}"
    for svg_path in svgs:
        try:
            tree = ET.parse(svg_path)
        except ET.ParseError as exc:
            pytest.fail(f"Invalid XML in {svg_path.name}: {exc}")
        root = tree.getroot()
        assert root.tag.endswith("svg"), f"{svg_path.name} root tag is {root.tag!r}, expected <svg>"

        if svg_path.name.startswith("bench_"):
            svg_text = svg_path.read_text(encoding="utf-8")
            m = FORBIDDEN_BENCH_DOC_RE.search(svg_text)
            assert m is None, (
                f"{svg_path.name} must NOT include {m.group(0)!r}; benchmark SVG comparison set "
                "is strictly {Stock IREE, per-model strongest specialized engine}"
            )
            win_m = FALSE_NSTAR_WIN_FLASHRT_RE.search(svg_text)
            assert win_m is None, (
                f"{svg_path.name} must NOT claim N* beats FlashRT (found {win_m.group(0)!r})"
            )
