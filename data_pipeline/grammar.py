"""Matched grammatical contrasts for the controlled event reader."""
import random


def contrasts(held_out=False):
    rng = random.Random(801 if held_out else 800)
    if held_out:
        names = "Vera Orla Tomas Petra Noor Emre".split()
        verbs = "rescued praised questioned escorted".split()
        nouns = "pilot baker farmer driver".split()
        locations = ["beside", "behind"]
        prefixes = ["At sunrise, ", "On Friday, "]
    else:
        names = "Finn Kira Remy Jules Alex Niko Robin".split()
        verbs = "visited hired followed invited greeted called helped thanked".split()
        nouns = "guard actor nurse teacher singer doctor student".split()
        locations = ["near", "with", "by", "next to"]
        prefixes = ["", "At noon, ", "In town, ", "During lunch, "]

    for _ in range(192 if held_out else 2400):
        a, b, c = rng.sample(names, 3)
        v, w = rng.sample(verbs, 2)
        prefix = rng.choice(prefixes)
        claim = f"{a} {v} {b}."
        yield "relative", claim, (
            f"{prefix}{a}, who {w} {c}, {v} {b}."
        ), f"{prefix}{c}, who {w} {a}, {v} {b}."
        yield "passive", claim, (
            f"{prefix}{b} was {v} by {a}, who {w} {c}."
        ), f"{prefix}{a} was {v} by {b}, who {w} {c}."

        def polarity(x, y):
            return f"{prefix}{x} was {v} by {a}, but {y} was not."

        pos, neg = polarity(b, c), polarity(c, b)
        if rng.randrange(2):
            claim = f"{b} was not {v} by {a}."
            pos, neg = neg, pos
        yield "negation", claim, pos, neg

        gift = rng.choice(["letter", "parcel"] if held_out else ["book", "key", "coin", "map"])
        yield "recipient", f"{b} received a {gift} from {a}.", (
            f"{prefix}{a} gave {b} a {gift} after meeting {c}."
        ), f"{prefix}{a} gave {c} a {gift} after meeting {b}."

        noun, other = rng.sample(nouns, 2)
        head, modifier = rng.choices(["one", "two"], k=2)
        subject = f"{head} {noun}{'s' if head == 'two' else ''}"
        phrase = f"{modifier} {other}{'s' if modifier == 'two' else ''}"
        stem = f"{subject} {rng.choice(locations)} {phrase}"
        right, wrong = ("is", "are") if head == "one" else ("are", "is")
        yield "agreement", "Is the sentence grammatical?", (
            f"{stem} {right} waiting."
        ), f"{stem} {wrong} waiting."

        def chain(x, y):
            first = f"{x} arrived before {c}"
            second = f"{c} arrived before {y}"
            if rng.randrange(2):
                first, second = second, first
            return f"{prefix}{first} and {second}."

        yield "transitive", f"{a} arrived before {b}.", chain(a, b), chain(b, a)


def variations():
    """Additional training frames with matched participants and independent clauses."""
    rng = random.Random(102)
    for _ in range(1800):
        a, b, c = rng.sample("Rory Finn Alex June Pat Lynn".split(), 3)
        verb, other = rng.sample("hired thanked greeted called visited invited".split(), 2)
        prefix = rng.choice(["", "At dawn, ", "After lunch, ", "On Monday, ", "Near home, "])
        claim = f"{a} {verb} {b}."
        yield claim, f"{prefix}{b} was {verb} by {a}.", f"{prefix}{a} was {verb} by {b}."
        yield claim, f"{prefix}{c} left and {a} {verb} {b}.", f"{prefix}{a} left and {c} {verb} {b}."
        yield claim, f"{a} {verb} {b} but {c} stayed.", f"{c} {verb} {b} but {a} stayed."
        yield claim, f"{a} {verb} {b} while {c} {other} {b}.", f"{a} {other} {b} while {c} {verb} {b}."
        yield f"{b} was not {verb}.", f"{a} {verb} {c}, not {b}.", f"{a} {verb} {b}, not {c}."
        yield f"{a} arrived before {b}.", f"{a} arrived first, then {c}, then {b}.", f"{b} arrived first, then {c}, then {a}."
        noun, modifier = rng.sample("car train dog cat horse friend boy girl".split(), 2)
        plural = rng.choice([True, False])
        head = rng.choice(["these", "those", "many"] if plural else ["this", "that", "each"])
        stem = f"{head} {noun}{'s' if plural else ''} near the {modifier}"
        right, wrong = ("are", "is") if plural else ("is", "are")
        yield "Is the sentence grammatical?", f"{stem} {right} here.", f"{stem} {wrong} here."
        qualifier = rng.choice(["eventually", "indirectly", "also", "ultimately", "partly"])
        timing = rng.choice(["just", "long", "immediately", "a day"])
        yield (f"{a} caused {b}.", f"{a} {qualifier} caused {b}.",
               f"{a} occurred {timing} before {b}.")
