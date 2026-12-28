#!/usr/bin/env python3
"""Audit controller-consumed reference ticks and raw-to-consumed delay; never changes MCAPs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mcap', type=Path)
    ap.add_argument('--json', type=Path)
    ap.add_argument('--check', action='store_true', help='exit nonzero if the reference acceptance checks fail')
    ap.add_argument('--n-fut-frames', type=int, default=10, help='configured reference future horizon; default 10')
    ap.add_argument('--delay-tolerance-ms', type=float, default=5.0)
    args = ap.parse_args()
    try:
        from holodeploy.collection.mcap_episode import read_episode
        from holodeploy.collection.reference_rate import control_tick_alignment, reference_provenance
    except ModuleNotFoundError as exc:
        if exc.name not in {"holodeploy.collection.mcap_episode", "holodeploy.collection.reference_rate"}:
            raise
        ap.error(f"MCAP alignment requires {exc.name}, which is unavailable in this build.")
    ep = read_episode(args.mcap)
    result = {'source': str(args.mcap), 'reference_source': reference_provenance(ep, 'tick50'),
              'tick_alignment': control_tick_alignment(ep)}
    latency = result['reference_source']['relative_latency']
    period = latency['control_period_ms']
    expected = (args.n_fut_frames + 2) * period if period else None
    delay = latency['delay_ms']
    checks = {'tick_one_to_one': result['tick_alignment']['one_to_one'],
              'ticks_continuous': result['tick_alignment']['continuous'],
              'same_log_time': result['tick_alignment']['same_tick_triples'] == result['tick_alignment']['same_log_time_triples'],
              'pair_rate_at_least_98_percent': (latency['pair_rate'] or 0) >= .98,
              'paired_qpos_equal': latency['paired_samples'] > 0 and latency['qpos_mismatches'] == 0,
              'delay_stable': expected is not None and bool(delay) and
                  all(abs(delay[k] - expected) <= args.delay_tolerance_ms for k in ('p05', 'median', 'p95'))}
    result.update(expected_delay_ms=expected, n_fut_frames=args.n_fut_frames,
                  delay_tolerance_ms=args.delay_tolerance_ms, checks=checks, passed=all(checks.values()))
    output = json.dumps(result, indent=2)
    if args.json:
        args.json.write_text(output + '\n')
    print(output)
    return int(args.check and not result['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
