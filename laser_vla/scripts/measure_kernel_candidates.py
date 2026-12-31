"""Compare compiler rankings with independent, precision-matched kernel trials."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import subprocess
from typing import Any, Iterable

from profile_window import resource_window, write_json

ROOT = Path(__file__).resolve().parents[1]
OPT = ROOT / 'build/iree/tools/laser_vla_opt/laser-vla-opt'
PROBE = ROOT / 'build/csrc/tests/bench_kernel_candidates'

# Measurement inputs, never dispatch predicates. Include partial waves, short
# sequences and off-grid row counts. No model name is needed by the probe.
CASES = (
    (10, 2048, 1024), (16, 2048, 2048), (40, 1536, 1536), (64, 2048, 2048),
    (96, 4096, 1024), (130, 2048, 2048), (192, 2048, 2048),
    (224, 6144, 2048), (392, 3072, 1024), (512, 2048, 2048),
    (1024, 2048, 2048), (2048, 2048, 2048), (35, 1792, 896),
    (117, 2304, 1536), (339, 1024, 2560), (837, 3072, 1536),
)


def rank(spec: dict[str, Any]) -> list[dict[str, Any]]:
    result = subprocess.run([str(OPT), '--laser-vla-rank'], input=json.dumps(spec),
                            capture_output=True, check=True, text=True, timeout=30)
    parsed = json.loads(result.stdout)
    if parsed['operator'] != spec:
        raise RuntimeError('compiler ranked a different request')
    return parsed['candidates']


def _dominates(lhs: dict, rhs: dict) -> bool:
    a = lhs['actual_latency_us'], lhs['working_set_bytes']
    b = rhs['actual_latency_us'], rhs['working_set_bytes']
    return a != b and a[0] <= b[0] and a[1] <= b[1]


def _physical_key(row: dict) -> tuple:
    # Distinct declared symbols can wrap an identical physical implementation.
    launches = row['launches']
    if not launches or any(x['symbol'] == 'unavailable' for x in launches):
        return ('unresolved', row['candidate'])
    return tuple((x['symbol'], tuple(x['grid']), tuple(x['block']), x['smem_bytes'], x['count']) for x in launches)


def summarize(groups: dict[str, list[dict]]) -> dict[str, Any]:
    frontier = []
    valid_decisions = agreements = pareto_hits = 0
    for key, rows in groups.items():
        if not rows:
            continue
        predicted = min(rows, key=lambda x: (x['est_latency_us'], x['estimated_vram_bytes']))
        passed = [row for row in rows if row.get('ok')]
        best = min(passed, key=lambda row: row['actual_latency_us']) if passed else None
        pareto = [row for row in passed if not any(_dominates(alt, row) for alt in passed)]
        distinct = len({_physical_key(row) for row in passed})
        complete = len(passed) == len(rows)
        # Failed trials remain visible and cannot produce a positive decision.
        score = len(rows) > 1 and (distinct > 1 or not complete)
        match = bool(complete and best and _physical_key(predicted) == _physical_key(best))
        hit = complete and predicted in pareto
        if score:
            valid_decisions += 1
            agreements += int(match)
            pareto_hits += int(hit)
        frontier.append(dict(regime=key, family='gemm', candidates=len(rows),
                             distinct_launch_sequences=distinct, complete=complete, scored=score,
                             estimated_winner=predicted['candidate'],
                             measured_winner=best['candidate'] if best else None,
                             pareto_candidates=[row['candidate'] for row in pareto],
                             agreement=match if score else None,
                             winner_on_frontier=hit if score else None))
    return dict(total_regimes=len(frontier), multi_candidate_regimes=valid_decisions,
                total_candidates_measured=sum(r.get('ok', False) for g in groups.values() for r in g),
                cost_model_winner_agreements=agreements,
                cost_model_agreement_rate=agreements / valid_decisions if valid_decisions else None,
                cost_model_pareto_rate=pareto_hits / valid_decisions if valid_decisions else None,
                frontier_by_regime=frontier)


def run(out: Path, *, warmup: int = 10, iters: int = 40,
        cases: Iterable[tuple[int, int, int]] = CASES, dry_run_cpu: bool = False,
        formats: Iterable[str] = ('BF16', 'MXFP8', 'NVFP4'), pdl: bool = False) -> dict:
    if min(warmup, iters) < 1:
        raise ValueError('positive warmup and iters are required')
    rows = []
    groups: dict[str, list[dict]] = {}
    for m, n, k in cases:
        for fmt in formats:
            spec = dict(role='GEMM', M=m, N=n, K=k, format=fmt, epilogue='NONE', batch=1, pdl=pdl)
            for candidate in rank(spec):
                weight, act = candidate['weight_fmt'], candidate['act_fmt']
                if weight != fmt or candidate['epilogue'] != spec['epilogue']:
                    raise RuntimeError(f'candidate precision or epilogue mismatch {candidate}')
                group = f'gemm_M{m}_N{n}_K{k}_W{weight}_A{act}'
                name = f"{candidate['kernel_id']}/{'x'.join(map(str, candidate['tile']))}"
                row = dict(regime=group, family='gemm', m=m, n=n, k=k, batch=1,
                           precision=weight, candidate=name, **candidate,
                           estimated_vram_bytes=candidate['est_vram_bytes'])
                if any(r['candidate'] == name for r in groups.get(group, ())):
                    raise ValueError(f'duplicate physical candidate {group} {name}')
                groups.setdefault(group, []).append(row)
                rows.append(row)
    if not rows:
        raise RuntimeError('empty candidate inventory')
    evidence = []
    if not dry_run_cpu:
        trials = rows.copy()
        random.Random(27031).shuffle(trials)
        # Keep lease intervals short and all candidates in one group identifiable
        # even if a worker fails. The sequence comes directly from the C++ CLI.
        for offset in range(0, len(trials), 32):
            batch = trials[offset:offset + 32]
            requests = ''.join(f"{r['kernel_id']} {r['weight_fmt']} {r['act_fmt']} {r['epilogue']} "
                               f"{r['m']} {r['n']} {r['k']} {r['tile'][1]} {int(r['pdl'])} {warmup} {iters}\n"
                               for r in batch)
            with resource_window(f'kernel sweep {offset}..{offset + len(batch)}') as window:
                child = subprocess.run([str(PROBE)], input=requests, capture_output=True, text=True,
                                       check=True, timeout=300)
            reports = [json.loads(line) for line in child.stdout.splitlines() if line.startswith('{')]
            if len(reports) != len(batch):
                raise ValueError(f'expected {len(batch)} measurements, received {len(reports)}')
            for row, result in zip(batch, reports, strict=True):
                row.update(result, window=len(evidence))
                if not result['ok']:
                    continue
                samples = result['samples_us']
                if len(samples) != iters or min(samples) <= 0 or not result['bit_exact']:
                    raise ValueError('incomplete measurement')
                hits = Counter(result['kernel_hits'])
                if row['kernel_id'] not in hits:
                    row.update(ok=False, error='runtime changed the selected implementation')
                    continue
                row['actual_latency_us'] = statistics.median(samples)
                row['p95_us'] = sorted(samples)[(95 * iters - 1) // 100]
                row['working_set_bytes'] = result['resident_bytes']
            evidence.append(window)
    payload = dict(schema='laser_vla.pareto_microkernel_sweep.v1',
                   timestamp_utc=datetime.now(timezone.utc).isoformat(), dry_run_cpu=dry_run_cpu,
                   warmup=warmup, iters=iters, pdl=pdl,
                   methodology=('Precision-matched projections. Each CUDA graph includes required input '
                                'quantization. Timed commands rotate weights across two L2 capacities per graph. Parameter packing, cache eviction and '
                                'the 192 sampled dot products for the numerical check are outside the events. '
                                'The inputs are exactly representable in all tested formats. Single-candidate '
                                'and identical-launch groups do not count as ranking successes.'),
                   windows=evidence, measurements=rows, uncovered_csrc_cutlass_gaps=[
                       dict(regime=r['regime'], candidate=r['candidate'], reason=r['error'])
                       for r in rows if r.get('ok') is False])
    if not dry_run_cpu:
        payload.update(summarize(groups))
    else:
        payload.update(total_regimes=len(groups), cost_model_agreement_rate=None,
                       cost_model_pareto_rate=None, frontier_by_regime=[])
    write_json(out, payload)
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--iters', type=int, default=40)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--pdl', action='store_true')
    parser.add_argument('--dry-run-cpu', action='store_true')
    args = parser.parse_args()
    data = run(**vars(args))
    print({k: data[k] for k in ('total_regimes', 'cost_model_agreement_rate', 'cost_model_pareto_rate')})
