"""Validate paired mission logs and summarize performance without loading PyTorch."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def grouped(path, field):
    groups = defaultdict(dict)
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = (row["seed"], row["episode"])
        group = groups[row[field]]
        if key in group:
            raise ValueError(f"Duplicate mission {key} in {path}")
        group[key] = row
    return groups


def paired(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Expected identical nonempty mission sets")
    wins, losses = 0, 0
    for key, row in left.items():
        if row["success"] != right[key]["success"]:
            if row["success"]:
                wins += 1
            else:
                losses += 1
    return dict(wins=wins, losses=losses, ties=len(left)-wins-losses)


def summary(path, reuse_path):
    data = grouped(path, "policy")
    reuse = grouped(reuse_path, "mode")
    policies = {}
    for name, group in data.items():
        rows = list(group.values())
        policies[name] = dict(
            n=len(rows),
            completed=sum(r["success"] for r in rows),
            blocks=[sum(r["success"] for r in rows if r["block"] == i) for i in range(4)],
            by_seed=[sum(r["success"] for r in rows if r["seed"] == s) for s in (42, 43, 44)],
            layout={k: sum(r["success"] for r in rows if r["layout"] == k)
                    for k in ("mixed", "bundle", "split")},
            recovered=sum(r["success"] and r["failures"] > 0 for r in rows),
            versus_fresh=paired(group, data["fresh"]),
            **{key: sum(r[key] for r in rows)
               for key in ("goals", "steps", "failures", "repairs", "switched", "recalled", "expanded")})
    totals = {}
    for name, group in reuse.items():
        totals[name] = dict(n=len(group), episodes_reused=sum(r["reused"]>0 for r in group.values()),
                            **{key: sum(r[key] for r in group.values())
                               for key in ("success", "reused", "expanded", "network_calls", "seconds",
                                           "repairs", "failures", "switched")})
    return dict(policies=policies, reuse=totals,
                shortcut_effect=paired(reuse["reuse"], reuse["search"]),
                repair_effect=paired(reuse["jam_repair"], reuse["jam_stop"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--missions", type=Path, default=Path("research/hierarchy_final.jsonl"))
    parser.add_argument("--reuse", type=Path, default=Path("research/strategy_reuse.jsonl"))
    args = parser.parse_args()
    print(json.dumps(summary(args.missions, args.reuse), indent=2))
