#!/usr/bin/env python3
"""Score SimplerEnv-Spatial (Google Robot, 20 tasks) from vla-evaluation-harness results.

Reads every ``*_aggregate.json`` under the given result directories (one per task and seed, written by
``vla_eval run`` / ``vla_eval merge``), checks that each task has 24 episodes for each seed, and prints
per-task success, Spatial Referring (SRef), Spatial Reasoning (SRsn) and their average (Avg). A task score
is its success rate over all its episodes; a suite score is the unweighted mean over its tasks.

    python tools/score_simplerenv_spatial.py results/simplerenv_spatial/google20/seed-* [--json out.json]
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

SREF = ('move_ordinal', 'move_ordinal_lemon_pepsi_real_overlay__vm24', 'pick_ordinal',
        'pick_distance_pear_sponge_sim_background_1__va24', 'pick_distance_rank_pear__va24',
        'move_ordinal_pear_sponge_sim_background_1__va24', 'pick_ordinal_lemon_pepsi__va24',
        'move_ordinal_vegetables', 'pick_relative_cubes', 'open_ordinal_drawer')
SRSN = ('pick_camera_rotation', 'move_direction_metric', 'pick_direction_metric', 'move_direction_metric_fruits',
        'pick_viewpoint_pear__va24', 'pick_viewpoint_lemon__va24', 'pick_metric_pear__va24',
        'move_compass_lemon__va24', 'pick_direction_metric_pear__va24', 'move_compass_apple__va24')
SEEDS = (20260810, 20260922, 20261022)
EPISODES = 24


def episode_success(episode):
    metrics = episode.get('metrics') or {}
    value = metrics.get('success', episode.get('success'))
    return bool(value) and not episode.get('failure_reason')


def load(dirs):
    runs = defaultdict(dict)  # task -> seed -> [successes by episode id]
    for d in dirs:
        for path in sorted(Path(d).rglob('*_aggregate.json')):
            agg = json.loads(path.read_text())
            config = agg.get('config') or {}
            task = config.get('subname')
            seed = (config.get('params') or {}).get('seed', agg.get('seed'))
            if task not in SREF+SRSN:
                continue
            episodes = [e for t in agg.get('tasks', []) for e in t.get('episodes', [])]
            by_id = {int(e['episode_id']): episode_success(e) for e in episodes}
            if seed in runs[task]:
                runs[task][seed].update(by_id)  # shards of one run
            else:
                runs[task][seed] = by_id
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dirs', nargs='+', help='harness output directories')
    p.add_argument('--json', type=Path, help='also write the scores to this file')
    p.add_argument('--allow-incomplete', action='store_true', help='score whatever is present')
    args = p.parse_args()
    runs = load(args.dirs)
    problems = []
    for task in SREF+SRSN:
        for seed in SEEDS:
            got = runs.get(task, {}).get(seed, {})
            if sorted(got) != list(range(EPISODES)):
                problems.append(f'{task} seed {seed}: {len(got)}/{EPISODES} episodes')
    if problems and not args.allow_incomplete:
        sys.exit('Incomplete results (use --allow-incomplete to score anyway):\n  ' + '\n  '.join(problems))
    rates = {}
    print(f"{'suite':5s} {'task':52s} {'success':>9s}")
    for suite, tasks in (('SRef', SREF), ('SRsn', SRSN)):
        for task in tasks:
            values = [v for seed in SEEDS for v in runs.get(task, {}).get(seed, {}).values()]
            rates[task] = sum(values)/len(values) if values else float('nan')
            print(f"{suite:5s} {task:52s} {sum(values):3d}/{len(values):<3d} {rates[task]*100:6.1f}")
    sref = statistics.mean(rates[t] for t in SREF)
    srsn = statistics.mean(rates[t] for t in SRSN)
    avg = statistics.mean(rates.values())
    print(f'\nSRef {sref*100:.2f}  SRsn {srsn*100:.2f}  Avg {avg*100:.2f}' + ('  (INCOMPLETE)' if problems else ''))
    if args.json:
        args.json.write_text(json.dumps(dict(SRef=sref, SRsn=srsn, Avg=avg, tasks=rates, incomplete=problems), indent=2)+'\n')


if __name__ == '__main__':
    main()
