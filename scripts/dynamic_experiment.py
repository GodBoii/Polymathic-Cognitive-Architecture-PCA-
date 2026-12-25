"""Paired controlled-English tests with independent, scenario-specific answer keys."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.dynamic_world import Retrieval, Timeline, question
from model_core.event_reader import load_reader, save_reader, train_reader
from model_core.language_workspace import ROOMS, load_models


def scenarios(i, rng):
    # Cycle through every permutation equally. Both versions change a single fact.
    a, b, c, d = list(itertools.permutations(ROOMS))[i % 24]
    x, y, z = rng.sample([f"thing{n}" for n in range(50)], 3)
    p, q = f"person{i}", f"friend{i}"
    cast = {p: "he", q: "she"}
    start = f"The {x} is inside the {y}. {p} carries the {y} into the {a}."
    for dest in (b, c):
        def case(name, text, queries):
            return name, text, queries, cast, x

        yield case("separation", f"{start} He removes the {x} and takes it to the {dest}. "
                   f"{q} moves the empty {y} into the {d}.",
                   [(f"Where is {x}?", dest), (f"Where is {y}?", d),
                    (f"Where was {x} previously?", a), (f"Where was {x} before event 2?", None)])
        yield case("hidden", f"{start} He hides the {x}. He walks to the {dest}. "
                   f"{q} places the {z} inside the {d}.",
                   [(f"Where is {x}?", dest), (f"Where was {x} initially?", a),
                    (f"Where was {x} after event 3?", a)])
        yield case("drop", f"{start} He goes to {dest}. He drops it. He enters the {d}.",
                   [(f"Where is {x}?", dest), (f"Where is {p}?", d),
                    (f"Where was {x} before event 3?", a)])
        yield case("transfer", f"{start} {q} enters the {d}. He gives the {y} to {q}. "
                   f"She goes to {dest}. He goes to {a}.",
                   [(f"Where is {x}?", dest), (f"Where was {x} after event 4?", d),
                    (f"Where is {y}?", dest)])
        yield case("missing", f"{start} He loses the {y}. {q} puts {z} in {dest}.",
                   [(f"Where is {x}?", None), (f"Where is {z}?", dest),
                    (f"Where was {x} initially?", a), ("Where is ghost?", None)])
        yield case("recovery", f"{start} He loses the {y}. {q} moves {y} into {dest}.",
                   [(f"Where was {x} after event 3?", None), (f"Where is {x}?", dest),
                    (f"Where was {x} previously?", a)])
        yield case("pickup", f"{p} enters the {a}. He picks up the {x}. He went into {dest}. "
                   f"He releases {x}. He goes to {d}.",
                   [(f"Where is it?", dest), (f"Where was {x} before event 2?", None),
                    (f"Where was {x} after event 2?", a)])
        yield case("reordered", f"{y} contains {x}. {q} moved {y} to {a}. "
                   f"She removed {x} from the {y}. She moved {y} to {dest}.",
                   [(f"Where is {x}?", a), (f"Where is {y}?", dest)])
        chain = [x] + [f"layer{k}" for k in range(1, 13)]
        links = [f"{left} is in {right}." for left, right in zip(chain, chain[1:])]
        random.Random(200+i).shuffle(links)
        yield case("deep", " ".join(links) + f" {p} carries layer12 to {a}. He goes to {dest}.",
                   [(f"Where is {x}?", dest), (f"Where was {x} initially?", a)])
        # New verb/preposition combinations absent from the training forms.
        yield case("new_syntax", f"{x} sits inside {y}. {p} takes {y} into {a}. "
                   f"He walks into {dest}.",
                   [(f"Where is {x}?", dest), (f"Where was {x} after event 2?", a)])


def random_histories(count):
    """Independent flat room ledger with a bag, its contents and a single courier."""
    for i in range(count):
        rng = random.Random(425000 + i)
        bag, person = f"bag{i}", f"courier{i}"
        items = [f"object{j}" for j in range(8)]
        rooms = list(ROOMS)
        rng.shuffle(rooms)
        for last in rooms[:2]:
            # Replay the same random actions in both members of each pair.
            gen = random.Random(81000 + i)
            state = {person: rooms[3]}
            inside = set()
            held = False
            history = [{}]
            lines = []

            def record(text):
                lines.append(text + ".")
                history.append(state.copy())

            record(f"{person} enters the {rooms[3]}")
            state[bag] = rooms[2]
            record(f"He moves {bag} to {rooms[2]}")
            for obj in items:
                state[obj] = state[bag]
                inside.add(obj)
                record(f"He puts {obj} in {bag}")

            for _ in range(40):
                op = gen.choice(["walk", "carry", "put", "detach", "drop", "lose", "move"])
                obj, room = gen.choice(items), gen.choice(rooms)
                if op == "walk":
                    state[person] = room
                    if held:
                        state[bag] = room
                    line = f"He goes to {room}"
                elif op == "carry":
                    held = True
                    state[bag] = state[person] = room
                    line = f"He carries {bag} to {room}"
                elif op == "put":
                    inside.add(obj)
                    state[obj] = state[bag]
                    line = f"He puts {obj} in {bag}"
                elif op == "detach" and obj in inside:
                    inside.remove(obj)
                    line = f"He removes {obj} from {bag}"
                elif op == "drop" and held:
                    held = False
                    line = f"He drops {bag}"
                elif op == "lose":
                    inside.discard(obj)
                    state[obj] = None
                    line = f"He loses {obj}"
                else:
                    held = False
                    state[bag] = room
                    line = f"He moves {bag} to {room}"
                for child in inside:
                    state[child] = state[bag]
                record(line)

            inside.add(items[0])
            state[items[0]] = state[bag]
            record(f"He puts {items[0]} in {bag}")
            state[bag] = last
            for child in inside:
                state[child] = last
            record(f"He moves {bag} to {last}")
            queries = [(f"Where is {obj}?", state[obj]) for obj in items]
            for _ in range(8):
                step = gen.randint(1, len(lines)-1)
                obj = gen.choice(items)
                queries.append((f"Where was {obj} after event {step}?", history[step].get(obj)))
            yield "random52", " ".join(lines), queries, {person: "he"}, bag


def read_batch(reader, cases):
    try:
        return reader.read_many([row[1] for row in cases])
    except ValueError:
        if len(cases) == 1:
            return [None]
        mid = len(cases)//2
        return read_batch(reader, cases[:mid]) + read_batch(reader, cases[mid:])


@torch.no_grad()
def benchmark(reader, renderer, workspace, count):
    rng = random.Random(931)
    cases = [case for i in range(count) for case in scenarios(i, rng)]
    cases.extend(random_histories(count))
    parsed = read_batch(reader, cases)
    full, single = Retrieval(workspace), Retrieval(workspace, single=True)
    totals, outcomes = {}, {}
    pending = []
    for (kind, story, questions, cast, focus), events in zip(cases, parsed):
        stats = totals.setdefault(kind, Counter())
        stats["stories"] += 1
        stats["queries"] += len(questions)
        stats["unknown_targets"] += sum(expected is None for _, expected in questions)
        story_id = (kind, stats["stories"])
        outcomes[story_id] = False
        timeline = Timeline(full, cast)
        if events is None:
            stats["reader_rejects"] += 1
            continue
        try:
            for event in events:
                timeline.apply(event)
        except ValueError:
            stats["state_rejects"] += 1
            continue
        outcomes[story_id] = True
        for text, expected in questions:
            q = question(text)
            result = timeline.query(q)
            name = result["name"]
            # The query in pickup is the only pronominal question. Its referent is
            # the object picked up, independently specified in the generated text.
            gold_name = focus if q.name == "it" else q.name
            predicted = result["room"]
            state = timeline.states[result["step"]]
            first, _ = single.locate(state, name)
            latest, _ = full.locate(timeline.states[-1], name)
            if q.time != "now":
                stats["historical"] += 1
                stats["latest_correct"] += latest == expected and name == gold_name
                stats["history_correct"] += predicted == expected and name == gold_name
            stats["one_read_correct"] += first == expected and name == gold_name
            stats["correct"] += predicted == expected and name == gold_name
            stats["unknown_predictions"] += predicted is None
            stats["unknown_correct"] += expected is None and predicted is None and name == gold_name
            stats["reads"] += result["reads"]
            if kind == "hidden" and q.time == "now":
                stats["hidden_retained"] += result["hidden"]
            if predicted is None:
                ok = expected is None and name == gold_name
                stats["exact"] += ok
                outcomes[story_id] &= ok
            else:
                pending.append((story_id, name, ROOMS.index(predicted), gold_name, expected, q.time))
    for offset in range(0, len(pending), 256):
        batch = pending[offset:offset+256]
        decoded = renderer.render(torch.tensor([r[2] for r in batch]), [r[1] for r in batch])
        for (sid, _, _, gold, expected, when), text in zip(batch, decoded):
            if when != "now":
                text = text.replace(" is ", " was ", 1)
            verb = "is" if when == "now" else "was"
            ok = expected is not None and text == f"{gold} {verb} in the {expected}."
            totals[sid[0]]["exact"] += ok
            outcomes[sid] &= ok
    for kind, stats in totals.items():
        stats["pairs_correct"] = sum(outcomes[kind, i] and outcomes[kind, i+1]
                                     for i in range(1, 2*count+1, 2))
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs <= 0:
        parser.error("Pair count must be positive")
    torch.set_num_threads(3)
    folder = args.root / "dynamic"
    folder.mkdir(parents=True, exist_ok=True)
    if args.train and any((folder/f"event.{seed}.pt").exists() for seed in (42, 43, 44)):
        raise FileExistsError("Event checkpoints already exist. Omit --train to evaluate.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as log:
        for seed in (42, 43, 44):
            path = folder / f"event.{seed}.pt"
            if args.train:
                save_reader(train_reader(seed), path)
            reader = load_reader(path)
            renderer, workspace = load_models(args.root/"language_v2"/f"reader.{seed}.pt",
                                              args.root/"structured"/f"aligned.{seed}.0.pt")
            results = benchmark(reader, renderer, workspace, args.pairs)
            for kind, row in results.items():
                print(json.dumps(dict(seed=seed, suite=kind, pairs=args.pairs, **row)), file=log, flush=True)
                print(seed, kind, row["exact"], row["queries"], row["pairs_correct"], flush=True)


if __name__ == "__main__":
    main()
