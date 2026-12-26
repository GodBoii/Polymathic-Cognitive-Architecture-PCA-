"""Audit paired trials and report pre-action reliability error against simulator rates."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.changing_rules import LENGTHS, MODES, PROBES, SCHEDULES, reliability


def read_trials(path):
    streams = {}
    for line in path.read_text(encoding="utf8").splitlines():
        record = json.loads(line)
        key = record["schedule"], record["mode"], record["seed"]
        rows = record["trials"]
        if key in streams or len(rows) != sum(LENGTHS[key[0]]):
            raise ValueError(f"Duplicate or incomplete stream {key}")
        for i, row in enumerate(rows):
            if (len(row) != 2+len(PROBES) or row[0] not in (0, 1)
                    or type(row[1]) is not int or not 0 <= row[1] <= (14 if i % 2 else 12)
                    or any(not 0 <= p <= 1 for p in row[2:])):
                raise ValueError(f"Invalid trial {key} at {i}")
        streams[key] = rows
    expected = {(s, m, seed) for s in SCHEDULES for m in MODES for seed in (42, 43, 44)}
    if set(streams) != expected:
        raise ValueError("Unexpected or missing streams")
    return streams


def summarize(streams, schedules, mode):
    wins = losses = solved = count = 0
    errors = {key: [] for key in ("all", "first", "early", "late", "unchanged",
                                 "early_new", "early_return")}
    for schedule in schedules:
        for seed in (42, 43, 44):
            rows = streams[schedule, mode, seed]
            baseline = streams[schedule, "decay", seed]
            i = 0
            previous = None
            seen = set()
            for regime, length in zip(SCHEDULES[schedule], LENGTHS[schedule]):
                truth = [reliability(k, regime) for k in PROBES]
                for step in range(length):
                    success, _, *rates = rows[i]
                    solved += success
                    count += 1
                    wins += success > baseline[i][0]
                    losses += success < baseline[i][0]
                    for j, rate in enumerate(rates):
                        error = (rate-truth[j])**2
                        errors["all"].append(error)
                        if previous is None or previous == truth:
                            continue
                        if previous[j] == truth[j]:
                            errors["unchanged"].append(error)
                        elif step == 0:
                            errors["first"].append(error)
                        elif step < 5:
                            errors["early"].append(error)
                            kind = "early_return" if regime in seen else "early_new"
                            errors[kind].append(error)
                        elif step >= length-3:
                            errors["late"].append(error)
                    i += 1
                previous = truth
                seen.add(regime)
    return dict(mode=mode, solved=solved, trials=count, wins=wins, losses=losses,
                **{k: round(mean(v), 5) for k, v in errors.items() if v})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("research/changing_rules.jsonl"))
    streams = read_trials(parser.parse_args().input)
    for names in [(s,) for s in SCHEDULES] + [("joint", "reverse"), ("joint", "reverse", "partial")]:
        print(" ".join(names))
        for mode in MODES:
            print(json.dumps(summarize(streams, names, mode)))


if __name__ == "__main__":
    main()
