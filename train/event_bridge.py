"""Fine-tune a separate semantic network with balanced role, time and cause interventions."""
from pathlib import Path
import random
import torch

from data_pipeline.meaning_pairs import encode
from model_core.event_bridge import bind
from model_core.meaning_qa import restore
from model_core.semantic_loop import Meaning, objective


def interventions(rng):
    for i in range(2000):
        a,b,c = rng.sample("Robin Maren Kira Finn Issa Niko June Alex Remy Jules".split(),3)
        verb = rng.choice(["hired","followed","notified","invited","called","visited","greeted"])
        action = rng.choice(["worked","taught","stayed","played","trained","studied"])
        event = rng.choice(["arrived","left","resigned","retired","joined","departed"])
        y = rng.randrange(1900,1980)
        z = y+rng.randrange(5,20)
        t = rng.randrange(y+1,z)
        before = y-rng.randrange(1,8)
        after = z+rng.randrange(1,8)
        def statement(x,y):
            return rng.choice([f"{x} {verb} {y}",f"{y} was {verb} by {x}"])
        def clause(x,y):
            return rng.choice([f"{x} {verb} {y}",f"{y} was {verb} by {x}",
                               f"At noon, {x} {verb} {y}",f"{c} retired before {x} {verb} {y}"])
        yield statement(a,b),clause(a,b),clause(b,a)
        yield statement(a,b),f"{c} met {b} and {a} {verb} {b}.",f"{a} met {b} and {c} {verb} {b}."
        def interval(x,lo,hi):
            return rng.choice([f"{x} {action} from {lo} to {hi}",f"{x} {action} between {lo} and {hi}",
                               f"From {lo} to {hi} {x} {action}",f"Between {lo} and {hi}, {x} {action}"])
        yield f"{a} {action} in {t}",interval(a,y,z),interval(a,z,after) if i%2 else interval(a,before,y)
        yield (f"{a} {action} in {t}",interval(a,y,z)+f". {c} {event} in {before}.",
               interval(c,y,z)+f". {a} {event} in {before}.")
        def dates(x,y):
            return rng.choice([f"{a} {event} in {x} and {b} {event} in {y}",
                               f"{b} {event} in {y}. {a} {event} in {x}",
                               f"In {y}, {b} {event}. In {x}, {a} {event}.",
                               f"{b} {event} during {y}. {a} {event} during {x}."])
        relation = rng.choice(["before","earlier than","after","later than"])
        pos,neg = dates(y,z),dates(z,y)
        if relation in ("after","later than"):
            pos,neg = neg,pos
        yield f"{a} {event} {relation} {b}",pos,neg
        def cause(x,y):
            return rng.choice([f"{x} caused {y}",f"{y} resulted from {x}",f"{y} happened because of {x}",
                               f"{x} led to {y}",f"{x} was responsible for {y}"])
        yield cause(a,b),cause(a,b),cause(b,a)
        yield cause(a,b),cause(a,b),rng.choice([f"{a} came before {b}",f"{a} occurred before {b}",
                                                  f"{b} followed {a}",f"{a} happened after {b}"])


def vary(sentence,rng):
    # Independently vary clause position, aspect, attribution and time adverbials.
    if rng.random()<.5:
        sentence = sentence.replace(" and ",rng.choice(["; ",", then ",", and then ",". "]),1)
    if rng.random()<.6:
        sentence = sentence.replace(". ",rng.choice(["; ",", and ",". Meanwhile, "]),1)
    if rng.random()<.65:
        sentence = rng.choice(["Reportedly, ","As stated by Otto, ","As Liv said, ",
                               "In the report, ","At last, ","Yesterday, "])+sentence
    return sentence


def balanced(rng):
    for i in range(3500):
        a,b,c = rng.sample("Robin Maren Kira Finn Issa Niko June Alex Remy Jules".split(),3)
        lo = rng.randrange(1900,1970)
        hi = lo+rng.randrange(4,20)
        mid = lo+2
        when = rng.choice(["during","in","around"])
        verb = rng.choice(["left","joined","started","ended","departed","arrived","married"])
        def dates(u,v):
            parts = [f"{a} {verb} {when} {u}",f"{b} {verb} {when} {v}"]
            rng.shuffle(parts)
            return vary(rng.choice([", and then ",". "," and ",", while "]).join(parts),rng)
        yield f"{a} {verb} before {b}",dates(lo,hi),dates(hi,lo)
        yield f"{a} {verb} after {b}",dates(hi,lo),dates(lo,hi)
        def effect(u,v):
            return vary(rng.choice([f"{v} happened because of {u}",f"{u} caused {v}",
                                    f"{u} led to {v}",f"{v} resulted from {u}"]),rng)
        yield f"{a} caused {b}",effect(a,b),effect(b,a)
        def interval(u,v):
            z = rng.choice([lo-3,hi+4])
            parts = [f"{u} worked from {lo} to {hi}",f"{v} began in {z}"]
            rng.shuffle(parts)
            return vary(". ".join(parts),rng)
        yield f"{a} worked in {mid}",interval(a,c),interval(c,a)


def run(folder,augmented=False,grammar=False,grammar5m=False):
    grammar = grammar or grammar5m
    torch.manual_seed(1456)
    torch.set_num_threads(2)
    examples = list(interventions(random.Random(1456)))
    if augmented or grammar:
        examples.extend(balanced(random.Random(946)))
    if grammar:
        from data_pipeline.grammar import contrasts, variations
        from model_core.event_bridge import restore_event
        if grammar5m:
            from model_core.expansion import GRAMMAR, expand
            model = expand(restore_event(folder, "cpu", "grammar.pt"), GRAMMAR).train()
        else:
            parent = restore_event(folder, "cpu", "varied.pt")
            model = Meaning(grammar=True)
            model.load_state_dict({**model.state_dict(), **parent.state_dict()})
        model.cuda()
        examples.extend((q, pos, neg) for _, q, pos, neg in contrasts())
        examples.extend(variations())
    else:
        model = restore(folder,"cuda").train()
    x = torch.tensor([[encode(*bind(q,s)) for s in (pos,neg)] for q,pos,neg in examples],
                     dtype=torch.int16,device="cuda")
    rate = .00008 if grammar5m else (.00065 if grammar else .001)
    opt = torch.optim.AdamW(model.parameters(),lr=rate)
    for epoch in range(2 if grammar5m else 6):
        total = 0.
        for ids in torch.randperm(len(x),device="cuda").split(112):
            batch = x[ids].flatten(0,1)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                rank,logits = model(batch)
            order = torch.arange(len(batch),device="cuda")
            loss = objective(rank.float(),logits.float(),order%2,order//2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        print(epoch+1,len(examples),float(total),flush=True)
    path = folder/("varied.pt" if augmented else "events.pt")
    if grammar:
        path = folder/("grammar5m.pt" if grammar5m else "grammar.pt")
    torch.save(model.cpu().state_dict(),path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--augmented",action="store_true")
    mode.add_argument("--grammar",action="store_true")
    mode.add_argument("--grammar5m",action="store_true")
    args = parser.parse_args()
    run(Path("train/runs/meaning"),args.augmented,args.grammar,args.grammar5m)
