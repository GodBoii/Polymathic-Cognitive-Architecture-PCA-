"""Locate the committed checkpoint and report the last autonomous comparison."""
import argparse
import json
from pathlib import Path

from train.autonomous import current


def status(folder):
    control = current(folder)
    if control is None:
        raise FileNotFoundError("Autonomous training has not saved a baseline yet")
    path = folder/control["slot"]/"model.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    result = {k:control[k] for k in ("step", "cycle", "attempts", "accepted")}
    result["model"] = str(path.resolve())
    if control["cycle"]:
        last = folder/f"cycle-{control['cycle']-1:06}.json"
        report = json.loads(last.read_text(encoding="utf8"))
        name = report["target"]
        result["last"] = dict(target=name, promoted=report["accepted"], decisions=report["decisions"],
                              before=[r[name] for r in report["before"]],
                              after=[r[name] for r in report["after"]])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", action="store_true", help="Print only the current accepted bundle path")
    result = status(Path("train/runs/private/foundation/auto"))
    print(result["model"] if parser.parse_args().path else json.dumps(result, indent=2))
