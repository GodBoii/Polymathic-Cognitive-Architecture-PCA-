"""Inspect a live experimental run and the policy that follows from its observations."""
import argparse

from discover_rules import HELD, INPUTS, MODES, OUTPUTS, SCHEDULES, SETTINGS, stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedule", choices=SCHEDULES, default="joint")
    parser.add_argument("--mode", choices=MODES, default="split")
    parser.add_argument("--seed", type=int, choices=range(42, 48), default=42)
    parser.add_argument("--cargo", type=int, choices=HELD, default=7,
                        help="Held-out cargo and room configuration")
    args = parser.parse_args()
    position = HELD.index(args.cargo)
    context = SETTINGS[4*args.cargo][:4]
    print("Test conditions", dict(zip(INPUTS[:4], context)))
    for row in stream(args.seed, args.schedule, args.mode):
        print(f"\nReview {row['block']+1}   inferred split {row['boundary']}   "
              f"observed sensor patterns {row['patterns']}/8")
        for name, report in row["report"].items():
            inputs = ", ".join(report["parents"]) or "constant"
            print(f"  {name:7} {report['event']:6} rule {report['slot']}   "
                  f"inputs {inputs}   support {report['support']:.3f}")
        selected = row["choices"][position]
        rates = row["predictions"][4*position:4*position+4]
        print("  Chosen boost and brace", SETTINGS[4*args.cargo+selected][-2:])
        for control, mask in (("boost", 2), ("brace", 1)):
            off, on = rates[selected & ~mask], rates[selected | mask]
            print(f"  Predicted effect of enabling {control} with the other setting fixed",
                  {name: round(b-a, 3) for name, a, b in zip(OUTPUTS, off, on)})
        print(f"  All test deliveries {row['success']}/16")


if __name__ == "__main__":
    main()
