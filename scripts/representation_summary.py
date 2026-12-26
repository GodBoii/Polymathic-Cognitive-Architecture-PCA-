"""Validate the representation ledger and compare paired interventions."""
import argparse

import json
from pathlib import Path
from statistics import mean

if __package__:
    from scripts.representation_study import BENCHES, FOLLOWUP, N, REPLICATION, SEEDS
else:
    from representation_study import BENCHES, FOLLOWUP, N, REPLICATION, SEEDS


def read_results(path):
    expected = {(s, b, m) for seeds, benches in ((SEEDS, BENCHES), (REPLICATION, FOLLOWUP))
                for s in seeds for b, modes in benches.items() for m in modes}
    rows = {}
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = row["seed"], row["bench"], row["mode"]
        if key not in expected or key in rows or len(row["trials"]) != N:
            raise ValueError(f"Invalid or repeated series {key}")
        probes = 0 if key[2] in ("no_probe", "informed") else 3
        for pair, choice, success, regret, effect, correct, mass, history in row["trials"]:
            if (pair not in range(16) or choice not in range(4) or success not in (0, 1)
                    or not 0 <= regret <= 1 or not 0 <= effect <= 2 or correct not in (0, 1)
                    or (mass is None if key[2] != "informed" else mass is not None)
                    or mass is not None and not 0 <= mass <= 1 or len(history) != probes
                    or any(len(h) != 4 or h[0] not in range(4) or not set(h[1:]) <= {0, 1}
                           for h in history)):
                raise ValueError(f"Invalid measurement for {key}")
        rows[key] = row["trials"]
    if set(rows) != expected:
        raise ValueError("Incomplete ledger")
    for (seed, bench, _), trials in rows.items():
        if any(a[0] != b[0] for a, b in zip(trials, rows[seed, bench, "full"])):
            raise ValueError("Unpaired test cases")
    return rows


def summary(trials):
    hidden = trials[::2]
    return dict(solved=sum(t[2] for t in trials), hidden=sum(t[2] for t in hidden),
                relation=sum(t[5] for t in trials), trials=len(trials),
                mass=None if hidden[0][6] is None else round(mean(t[6] for t in hidden), 5),
                regret=round(mean(t[3] for t in trials), 5),
                effect=round(mean(t[4] for t in trials), 5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("research/representations.jsonl"))
    rows = read_results(parser.parse_args().input)
    for seeds, benches in ((SEEDS, BENCHES), (REPLICATION, FOLLOWUP)):
        print("Seeds", seeds.start, "through", seeds.stop-1)
        for bench, modes in benches.items():
            for mode in modes:
                trials = [t for s in seeds for t in rows[s, bench, mode]]
                print(bench, mode, json.dumps(summary(trials)))


if __name__ == "__main__":
    main()
