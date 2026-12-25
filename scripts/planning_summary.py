"""Summarize raw per-mission records with paired comparisons and no ML dependencies."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(path):
    groups = defaultdict(list)
    keys = set()
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = (row["seed"], row["domain"], row["index"])
        if key in keys:
            raise ValueError(f"Duplicate trial {key}")
        keys.add(key)
        stats = row["results"]
        groups[row["domain"]].append(stats)
        if "adaptive" in stats:
            groups["visible"].append(stats)
            if "search" in stats:
                groups["search_subset"].append(stats)
    report = {}
    for domain, records in groups.items():
        metrics = {}
        for mode in records[0]:
            if not all(mode in row for row in records):
                continue
            values = [r[mode] for r in records]
            metrics[mode] = dict(n=len(values), success=sum(x["success"] for x in values))
            if "value" in values[0]:
                metrics[mode].update(simulated=sum(x["simulated"] for x in values),
                                     routed=sum(x["simulated"] > 0 for x in values),
                                     decisions=sum(x["calls"] for x in values),
                                     mean_actions=mean(x["actions"] for x in values),
                                     value_brier=mean((x["success"]-x["value"])**2 for x in values))
            if "inspections" in values[0]:
                metrics[mode].update(mean_search_actions=mean(x["inspections"] for x in values),
                                     found=sum(x["found"] for x in values))
        if "adaptive" in metrics:
            metrics["adaptive_vs_random"] = {
                "wins": sum(r["adaptive"]["success"] and not r["random"]["success"] for r in records),
                "losses": sum(r["random"]["success"] and not r["adaptive"]["success"] for r in records),
            }
            metrics["extra_vs_greedy"] = {
                "wins": sum(r["lookahead"]["success"] and not r["greedy"]["success"] for r in records),
                "losses": sum(r["greedy"]["success"] and not r["lookahead"]["success"] for r in records),
            }
        report[domain] = metrics
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("research/learned_missions.jsonl"))
    args = parser.parse_args()
    print(json.dumps(summarize(args.input), indent=2))
