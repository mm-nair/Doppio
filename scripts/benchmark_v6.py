import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import statistics
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('--binary', default='./target/release/doppio')
parser.add_argument('--out', required=True)
parser.add_argument('--hands', type=int, default=10000)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--seeds', type=int, nargs='+', default=[104729, 130363, 155921, 196613, 262147])
parser.add_argument('--tables', nargs='+', default=['real-openpoker', 'real-atm', 'real-sharks', 'deep-openpoker', 'mixed', 'fish'])
args = parser.parse_args()
output_directory = pathlib.Path(args.out)
output_directory.mkdir(parents=True, exist_ok=True)


def run(job):
    strategy, table, seed = job
    stem = output_directory / f'{strategy}-{table}-{seed}'
    environment = dict(os.environ, DOPPIO_SIM_REPORT=str(stem.with_suffix('.json').absolute()))
    with stem.with_suffix('.log').open('w') as log:
        subprocess.run(['nice', '-n', '19', args.binary, 'sim', '--hands', str(args.hands), '--strategy', strategy, '--table', table, '--seed', str(seed)], env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = json.loads(stem.with_suffix('.json').read_text())
    assert abs(sum(player[1] for player in report['per_player_net'])) == 0
    print(f'{strategy} {table} {seed}: {report["bb_per_100"]:+.1f} BB/100', flush=True)
    return job, report


jobs = [(strategy, table, seed) for table in args.tables for seed in args.seeds for strategy in ['v5', 'v6']]
with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
    reports = dict(executor.map(run, jobs))
summary = {}
for table in args.tables:
    differences = []
    seed_differences = []
    for seed in args.seeds:
        old = reports['v5', table, seed]['hero_deltas_bb']
        new = reports['v6', table, seed]['hero_deltas_bb']
        differences.extend(b - a for a, b in zip(old, new, strict=True))
        seed_differences.append(100 * (statistics.mean(new) - statistics.mean(old)))
    mean_difference = 100 * statistics.mean(differences)
    standard_error = 100 * statistics.stdev(differences) / math.sqrt(len(differences))
    summary[table] = {
        'hands_per_strategy': len(differences),
        'v5_bb100': statistics.mean(reports['v5', table, seed]['bb_per_100'] for seed in args.seeds),
        'v6_bb100': statistics.mean(reports['v6', table, seed]['bb_per_100'] for seed in args.seeds),
        'paired_difference_bb100': mean_difference,
        'paired_normal_95_ci': [mean_difference - 1.96 * standard_error, mean_difference + 1.96 * standard_error],
        'seed_differences_bb100': seed_differences,
        'seed_cluster_t_95_ci': [mean_difference - 2.7764451051977987 * statistics.stdev(seed_differences) / math.sqrt(5), mean_difference + 2.7764451051977987 * statistics.stdev(seed_differences) / math.sqrt(5)] if len(seed_differences) == 5 else None,
        'max_average_decision_ms': max(reports['v6', table, seed]['avg_decision_ms'] for seed in args.seeds),
    }
(output_directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
