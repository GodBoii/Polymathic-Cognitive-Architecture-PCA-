"""Train language interfaces separately and score full stories against simulator labels."""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.language_workspace import (
    CAPACITY, CHILD, LENGTH, OUTPUT, PARENT, QUERY, ROOMS, VOCAB, ReaderRenderer,
    answer, features, load_models, parse, tokenize,
)

FACTS = ("the X is inside the Y", "X is in Y", "the Y contains the X", "Y holds X",
         "the X sits in the Y", "in the Y is the X", "the Y has the X inside",
         "X is located in the Y", "the Y holds the X", "Y contains X")
QUESTIONS = ("where is the Q", "where can i find Q", "which room contains the Q",
             "where is Q located", "which room holds Q")
NOVEL = ("the X is currently inside the Y", "the Y currently holds the X",
         "inside Y is X", "X sits inside Y")
NEW_QUESTIONS = ("where is the Q currently located", "which room has Q inside")
TRANSFER = ("the X is in Y", "the Y contains X", "the X sits inside the Y",
            "in Y is the X", "the Y holds X", "X is inside Y")
TRANSFER_QUERIES = ("where can i find the Q", "which room currently contains Q", "where is Q")
LABELS = {"X": CHILD, "Y": PARENT, "Q": QUERY}


def train(seed, steps):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = ReaderRenderer()
    opt = torch.optim.AdamW(model.parameters(), lr=.005)
    for _ in range(steps):
        batch, labels = [], []
        for _ in range(64):
            template = rng.choice(FACTS + QUESTIONS).split()
            words = [rng.choice(("ball", "bag", "box", "key", "cup")) if w in LABELS else w
                     for w in template]
            batch.append(features(words))
            labels.append([LABELS.get(w, 0) for w in template] + [-100]*(LENGTH-len(words)))
        logits = model(torch.tensor(batch))
        rooms = torch.arange(4)
        targets = torch.tensor([[0, 1, 2, 3, 4, OUTPUT.index(room), OUTPUT.index(".")] for room in ROOMS])
        rendered = model.decode(rooms, targets[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), torch.tensor(labels))
        loss = loss + F.cross_entropy(rendered.transpose(1, 2), targets[:, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def stories(depth, suite, count):
    rng = random.Random((27000 if suite == "transfer" else 18000) + depth)
    for _ in range(count):
        names = [f"item{i}" for i in range(CAPACITY)]
        rng.shuffle(names)
        # Identical topology across wording conditions. Intervene on the last edge.
        query = names[0]
        facts = dict(zip(names[:depth-1], names[1:depth]))
        room = rng.choice(ROOMS)
        facts[names[depth-1]] = room
        for i in range(depth, CAPACITY):
            facts[names[i]] = rng.choice(names[:i] + list(ROOMS))
        order = names.copy()
        rng.shuffle(order)
        forms = [rng.random() for _ in order]
        patterns = {"familiar": FACTS, "novel": NOVEL, "transfer": TRANSFER}[suite]
        questions = {"familiar": QUESTIONS, "novel": NEW_QUESTIONS, "transfer": TRANSFER_QUERIES}[suite]
        question = rng.choice(questions).replace("Q", query)
        for target in (room, ROOMS[(ROOMS.index(room)+1) % 4]):
            facts[names[depth-1]] = target
            sentences = [patterns[int(u*len(patterns))].replace("X", x).replace("Y", facts[x])
                         for x, u in zip(order, forms)]
            yield sentences + [question], dict(facts), query, target


@torch.no_grad()
def evaluate(language, workspace, depth, suite, count, constrained):
    cases = list(stories(depth, suite, count))
    sentences = [[tokenize(s) for s in case[0]] for case in cases]
    unique = list(dict.fromkeys(tuple(features(c)) for story in sentences for c in story))
    predictions = language.predict_roles(torch.tensor(unique), constrained).tolist()
    tags = dict(zip(unique, predictions))
    parsed, indices = [], []
    graph = query = 0
    for i, story in enumerate(sentences):
        try:
            p = parse(story, [tags[tuple(features(c))] for c in story])
        except ValueError:
            continue
        parsed.append(p)
        indices.append(i)
        graph += p.facts == cases[i][1]
        query += p.query == cases[i][2]
    total = len(cases)
    exact = [False]*total
    reads = correct = short = 0
    if parsed:
        ids = torch.tensor([p.ids for p in parsed])
        logits, used = workspace.adaptive(ids, limit=CAPACITY)
        rooms = logits.argmax(-1)
        words = language.render(rooms, [p.query for p in parsed])
        first = workspace(ids).argmax(-1).tolist()
        reads = float(used.float().mean())
        for i, room, text, single in zip(indices, rooms.tolist(), words, first):
            _, _, name, target = cases[i]
            correct += ROOMS[room] == target
            short += ROOMS[single] == target
            exact[i] = text == f"{name} is in the {target}."
    paired = sum(a and b for a, b in zip(exact[::2], exact[1::2]))
    return dict(depth=depth, suite=suite, constrained=constrained, n=total, rejected=total-len(parsed), graph=graph/total,
                query=query/total, one_read=short/total, room=correct/total, exact=sum(exact)/total,
                paired=paired/count, mean_reads_accepted=reads)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspaces", type=Path, default=Path("train/runs/structured"))
    parser.add_argument("--output", type=Path, default=Path("train/runs/language_v2"))
    parser.add_argument("--ask")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--pairs", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.ask:
        models = load_models(args.output/"reader.42.pt", args.workspaces/"aligned.42.0.pt")
        try:
            print(json.dumps(answer(*models, args.ask), indent=2))
        except ValueError as error:
            parser.error(str(error))
        return
    if min(args.steps, args.pairs) <= 0:
        parser.error("Steps and pairs must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"results.jsonl").open("x", encoding="utf8") as log:
        for seed in (42, 43, 44):
            checkpoint = args.output/f"reader.{seed}.pt"
            model = train(seed, args.steps)
            torch.save(dict(state=model.state_dict(), vocab=VOCAB, output=OUTPUT), checkpoint)
            models = load_models(checkpoint, args.workspaces/f"aligned.{seed}.0.pt")
            for suite, constrained in (("familiar", True), ("novel", False), ("novel", True),
                                       ("transfer", False), ("transfer", True)):
                for depth in (1, 3, 5, 10, 20):
                    result = evaluate(*models, depth, suite, args.pairs, constrained)
                    print(json.dumps(dict(seed=seed, steps=args.steps, **result)), file=log, flush=True)
                    print(seed, suite, constrained, depth, result["exact"], result["rejected"], flush=True)


if __name__ == "__main__":
    main()
