"""Verify the discovery experiment ledger and summarize by schedule and policy."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.discover_rules import (BATCH, MODES, OUTPUTS, PASSIVE, SCHEDULES, SWITCHES, TRAIN,
                                    parents, truth)


def read_results(path):
    groups = defaultdict(list)
    seen = set()
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        s, m, seed, b = (row[k] for k in ("schedule", "mode", "seed", "block"))
        key = s, m, seed, b
        if (key in seen or s not in SCHEDULES or m not in MODES or seed not in range(42, 48)
                or b not in range(len(SCHEDULES[s])) or len(row["trials"]) != BATCH):
            raise ValueError(f"Invalid or duplicate block {key}")
        for index, *bits in row["trials"]:
            if (index not in (PASSIVE if m == "passive" else TRAIN)
                    or len(bits) != len(OUTPUTS) or any(v not in (0, 1) for v in bits)):
                raise ValueError(f"Invalid probe in {key}")
        if (not 0 <= row["success"] <= 16 or not 0 <= row["oracle"] <= 16
                or any(not 0 <= row[k] <= 1 for k in ("effect", "regret", "mse"))):
            raise ValueError(f"Invalid measurements in {key}")
        seen.add(key)
        groups[s, m].append(row)
    if len(seen) != 6*len(MODES)*sum(map(len, SCHEDULES.values())):
        raise ValueError("Incomplete experiment")
    return groups


def summarize(rows):
    correct = tag = 0
    events = Counter()
    for row in rows:
        actual = SWITCHES.get(row["schedule"], (0,)*10)[row["block"]]
        if row["boundary"] is not None:
            events["detected" if actual else "false_alarm"] += 1
            if actual and abs(row["boundary"]-actual) <= 3:
                events["within_three"] += 1
        code = SCHEDULES[row["schedule"]][row["block"]]
        expected = parents(truth(tuple(map(int, code))))
        for name, target in expected.items():
            record = row["report"][name]
            correct += set(target) == set(record["parents"])
            tag += "tag" in record["parents"]
            events[record["event"]] += 1
    return dict(correct=correct, tag=tag, new=events["new"], recall=events["recall"],
                detected=events["detected"], false_alarm=events["false_alarm"],
                within_three=events["within_three"],
                success=sum(r["success"] for r in rows), oracle=sum(r["oracle"] for r in rows),
                **{k: round(mean(r[k] for r in rows), 5) for k in ("mse", "effect", "regret")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("research/discovery.jsonl"))
    groups = read_results(parser.parse_args().input)
    for names in [(s,) for s in SCHEDULES] + [("joint", "partial"), ("offset", "irregular")]:
        for mode in MODES:
            rows = [r for s in names for r in groups[s, mode]]
            print("+".join(names), mode, json.dumps(summarize(rows)))


if __name__ == "__main__":
    main()
