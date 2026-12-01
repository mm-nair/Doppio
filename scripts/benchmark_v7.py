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
parser.add_argument('--hands', type=int, default=6000)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--seeds', type=int, nargs='+', default=[104729, 130363, 155921, 196613, 262147])
parser.add_argument(
    '--tables',
    nargs='+',
    default=['real-openpoker', 'real-atm', 'real-sharks', 'deep-openpoker', 'mixed', 'fish'],
)
parser.add_argument('--h2h-hands', type=int, default=10000)
args = parser.parse_args()
output_directory = pathlib.Path(args.out)
output_directory.mkdir(parents=True, exist_ok=True)


def run(job):
    strategy, table, seed, hands = job
    stem = output_directory / f'{strategy}-{table}-{seed}'
    environment = dict(os.environ, DOPPIO_SIM_REPORT=str(stem.with_suffix('.json').absolute()))
    with stem.with_suffix('.log').open('w') as log:
        subprocess.run(
            [
                'nice', '-n', '19', args.binary, 'sim',
                '--hands', str(hands),
                '--strategy', strategy,
                '--table', table,
                '--seed', str(seed),
            ],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    report = json.loads(stem.with_suffix('.json').read_text())
    assert abs(sum(player[1] for player in report['per_player_net'])) == 0
    print(f'{strategy} {table} {seed}: {report["bb_per_100"]:+.1f} BB/100 ({report["avg_decision_ms"]:.3f} ms)', flush=True)
    return (strategy, table, seed), report


jobs = [
    (strategy, table, seed, args.hands)
    for table in args.tables
    for seed in args.seeds
    for strategy in ['v6', 'v7']
]
h2h_jobs = [('v7', 'v7-vs-v6', seed, args.h2h_hands) for seed in args.seeds[:3]]

with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
    reports = dict(executor.map(run, jobs + h2h_jobs))

summary = {}
for table in args.tables:
    differences = []
    seed_differences = []
    for seed in args.seeds:
        old = reports['v6', table, seed]['hero_deltas_bb']
        new = reports['v7', table, seed]['hero_deltas_bb']
        differences.extend(b - a for a, b in zip(old, new, strict=True))
        seed_differences.append(100 * (statistics.mean(new) - statistics.mean(old)))
    mean_difference = 100 * statistics.mean(differences)
    standard_error = 100 * statistics.stdev(differences) / math.sqrt(len(differences))
    summary[table] = {
        'hands_per_strategy': len(differences),
        'v6_bb100': round(statistics.mean(reports['v6', table, seed]['bb_per_100'] for seed in args.seeds), 2),
        'v7_bb100': round(statistics.mean(reports['v7', table, seed]['bb_per_100'] for seed in args.seeds), 2),
        'paired_difference_bb100': round(mean_difference, 2),
        'paired_normal_95_ci': [
            round(mean_difference - 1.96 * standard_error, 2),
            round(mean_difference + 1.96 * standard_error, 2),
        ],
        'seed_differences_bb100': [round(x, 2) for x in seed_differences],
        'max_average_decision_ms': round(
            max(reports['v7', table, seed]['avg_decision_ms'] for seed in args.seeds), 3
        ),
    }

h2h_team_a = []
for seed in args.seeds[:3]:
    pnet = reports['v7', 'v7-vs-v6', seed]['per_player_net']
    team_a_bb = (pnet[0][2] + pnet[2][2] + pnet[4][2]) / 3.0
    h2h_team_a.append(round(team_a_bb, 2))
summary['v7-vs-v6'] = {
    'hands_per_seed': args.h2h_hands,
    'team_v7_avg_bb100_per_seat': round(statistics.mean(h2h_team_a), 2),
    'per_seed_team_v7_bb100': h2h_team_a,
}

(output_directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
