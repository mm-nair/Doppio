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
parser.add_argument('--workers', type=int, default=6)
parser.add_argument(
    '--seeds',
    type=int,
    nargs='+',
    default=[104729, 130363, 155921, 196613, 262147],
)
parser.add_argument(
    '--tables',
    nargs='+',
    default=[
        'season18-meta',
        'real-openpoker',
        'deep-openpoker',
        'real-sharks',
        'real-atm',
        'mixed',
        'fish',
        'sharks',
    ],
)
parser.add_argument('--h2h-hands', type=int, default=10000)
parser.add_argument('--h2h-seeds', type=int, default=5)
args = parser.parse_args()
output_directory = pathlib.Path(args.out)
output_directory.mkdir(parents=True, exist_ok=True)


def run(job):
    strategy, table, seed, hands = job
    stem = output_directory / f'{strategy}-{table}-{seed}'
    environment = dict(
        os.environ,
        DOPPIO_SIM_REPORT=str(stem.with_suffix('.json').absolute()),
    )
    with stem.with_suffix('.log').open('w') as log:
        subprocess.run(
            [
                'nice',
                '-n',
                '19',
                args.binary,
                'sim',
                '--hands',
                str(hands),
                '--strategy',
                strategy,
                '--table',
                table,
                '--seed',
                str(seed),
            ],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    report = json.loads(stem.with_suffix('.json').read_text())
    assert abs(sum(player[1] for player in report['per_player_net'])) == 0
    print(
        f'{strategy:3s} {table:15s} {seed}: {report["bb_per_100"]:+7.1f} BB/100 '
        f'({report["avg_decision_ms"]:.3f} ms)',
        flush=True,
    )
    return (strategy, table, seed), report


jobs = [
    (strategy, table, seed, args.hands)
    for table in args.tables
    for seed in args.seeds
    for strategy in ['v7', 'v8']
]
h2h_seeds = args.seeds[: args.h2h_seeds]
h2h_jobs = [('v8', 'v8-vs-v7', seed, args.h2h_hands) for seed in h2h_seeds]

with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
    reports = dict(executor.map(run, jobs + h2h_jobs))

summary = {}
for table in args.tables:
    differences = []
    seed_differences = []
    for seed in args.seeds:
        old = reports['v7', table, seed]['hero_deltas_bb']
        new = reports['v8', table, seed]['hero_deltas_bb']
        differences.extend(b - a for a, b in zip(old, new, strict=True))
        seed_differences.append(100 * (statistics.mean(new) - statistics.mean(old)))
    mean_difference = 100 * statistics.mean(differences)
    standard_error = 100 * statistics.stdev(differences) / math.sqrt(len(differences))
    z_score = mean_difference / standard_error if standard_error > 0 else 0.0
    v7_mean = statistics.mean(reports['v7', table, seed]['bb_per_100'] for seed in args.seeds)
    v8_mean = statistics.mean(reports['v8', table, seed]['bb_per_100'] for seed in args.seeds)
    summary[table] = {
        'hands_per_strategy': len(differences),
        'v7_bb100': round(v7_mean, 2),
        'v8_bb100': round(v8_mean, 2),
        'paired_difference_bb100': round(mean_difference, 2),
        'paired_normal_95_ci': [
            round(mean_difference - 1.96 * standard_error, 2),
            round(mean_difference + 1.96 * standard_error, 2),
        ],
        'paired_z': round(z_score, 2),
        'seed_differences_bb100': [round(x, 2) for x in seed_differences],
        'v7_max_decision_ms': round(
            max(reports['v7', table, seed]['avg_decision_ms'] for seed in args.seeds), 3
        ),
        'v8_max_decision_ms': round(
            max(reports['v8', table, seed]['avg_decision_ms'] for seed in args.seeds), 3
        ),
    }

h2h_team_v8 = []
for seed in h2h_seeds:
    pnet = reports['v8', 'v8-vs-v7', seed]['per_player_net']
    team_v8_bb = (pnet[0][2] + pnet[2][2] + pnet[4][2]) / 3.0
    h2h_team_v8.append(round(team_v8_bb, 2))
h2h_mean = statistics.mean(h2h_team_v8)
h2h_sd = statistics.stdev(h2h_team_v8) if len(h2h_team_v8) > 1 else 0.0
h2h_se = h2h_sd / math.sqrt(len(h2h_team_v8)) if len(h2h_team_v8) > 1 else 0.0
summary['v8-vs-v7'] = {
    'hands_per_seed': args.h2h_hands,
    'total_seat_hands_per_team': args.h2h_hands * len(h2h_seeds) * 3,
    'team_v8_avg_bb100_per_seat': round(h2h_mean, 2),
    'team_v8_seed_95_ci': [
        round(h2h_mean - 1.96 * h2h_se, 2),
        round(h2h_mean + 1.96 * h2h_se, 2),
    ],
    'per_seed_team_v8_bb100': h2h_team_v8,
    'v8_max_decision_ms': round(
        max(reports['v8', 'v8-vs-v7', seed]['avg_decision_ms'] for seed in h2h_seeds), 3
    ),
}

(output_directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
