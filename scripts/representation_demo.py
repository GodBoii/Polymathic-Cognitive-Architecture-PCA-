"""Inspect transfer, interventions and a delivery with the gate hidden by default."""
import argparse
from pathlib import Path

from representation_study import (Belief, N, execute, laws, pair_probabilities,
                                  planner, testing, training)
from model_core.concept_memory import ConceptMemory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=range(42, 60), default=42)
    parser.add_argument("--case", type=int, choices=range(N), default=0)
    parser.add_argument("--examples", type=int, choices=(24, 48, 96), default=96)
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save", type=Path)
    files.add_argument("--load", type=Path)
    args = parser.parse_args()
    if args.load:
        memory = ConceptMemory.load(args.load)
    else:
        memory, _, _ = ConceptMemory.learn(*training(args.seed, False, 768), args.seed)
        if args.save:
            memory.save(args.save)
    print("Object categories", len(memory.encoder.centers), "Transferred partitions", sorted(memory.groups))
    x, actions, outcomes = training(args.seed, True, 96)
    n = args.examples
    rates, _, rules = memory.adapt(x[:n], actions[:n], outcomes[:n])
    for name, rule in zip(("pickup", "cross", "spill"), rules):
        print(name, "depends on", rule)
    values = planner(outcomes[:n]).values(rates.reshape(-1, 3), 5, 3)[:, 0].reshape(-1, 4)
    tracks, ids, noise, draws = testing(args.seed, True, N)
    i = args.case
    belief = Belief(rates, pair_probabilities(memory.encoder, tracks[i:i+1])[0])
    environment = laws(True)[ids[i]]
    k = len(memory.encoder.centers)
    print("Prior gate probabilities", belief.p.reshape(k, k).sum(0).round(3))
    for draw in noise[i]:
        action = belief.experiment()
        bits = (draw < environment[action]).astype(int)
        belief.observe(action, bits)
        print("Boost and brace", divmod(action, 2), "Readings", bits,
              "Gate probabilities", belief.p.reshape(k, k).sum(0).round(3))
    choice = belief.decide(values)
    print("Expected success for 00, 01, 10, 11", (belief.p @ values).round(3))
    print("Selected boost and brace", divmod(choice, 2))
    print("Delivered", execute(environment[choice], draws[i]))


if __name__ == "__main__":
    main()
