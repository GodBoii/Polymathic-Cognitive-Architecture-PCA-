"""Train relation composition on delexicalized prompts, excluding all real answer pairs."""
import random

import torch
from torch.nn import functional as F

from model_core.transfer import OPS, Transfer, encode
from train.factual_memory import curriculum

PATTERNS = {
    "unknown": ["What color are entity and entity?", "Is entity bigger than entity?",
                "Which of entity and entity is more abundant?", "compare entity and entity",
                "Which is more massive entity or entity?", "Who discovered entity and entity?",
                "Which element is heavier, entity or entity?", "Are entity and entity planets?",
                "Which capital is larger, entity or entity?", "entity and entity are related how?"],
    "gap": ["atomic number difference for entity and entity", "How far apart are the atomic numbers of entity and entity?",
            "give the gap in atomic numbers between entity and entity", "absolute difference between entity and entity atomic numbers"],
    "sum": ["add the atomic numbers of entity and entity", "sum of atomic numbers for entity and entity",
            "what is the total of the atomic numbers of entity and entity?", "entity and entity atomic numbers combined"],
    "years": ["how many years apart were entity and entity {event}?", "year difference between entity and entity",
              "gap in years for entity and entity", "how many years separate entity and entity?"],
    "same_author": ["do entity and entity have the same author?", "did the same person write entity and entity?",
                    "were entity and entity written by the same writer?", "do entity and entity share an author?"],
    "alphabetical": ["which capital comes first alphabetically, entity or entity?",
                     "alphabetically first capital of entity and entity",
                     "sort the capitals of entity and entity alphabetically and give the first"],
}
for label, adjectives in (("higher", ["greater","higher","larger","biggest","highest"]),
                          ("lower", ["lower","smaller","lesser","lowest","smallest"])):
    PATTERNS[label], PATTERNS[label+"_symbol"] = [], []
    for adj in adjectives:
        for what, op in (("element", label), ("chemical symbol", label+"_symbol")):
            PATTERNS[op].extend([f"give the {what} with the {adj} atomic number, entity or entity",
                                 f"entity and entity: which {what} has the {adj} atomic number?",
                                 f"which has the {adj} atomic number entity or entity? answer with the {what}"])
for label, adjectives in (("earlier", ["earlier","first","sooner"]), ("later", ["later","last","more recently"])):
    PATTERNS[label] = [q for adj in adjectives for q in
                       (f"which was {{event}} {adj}, entity or entity?",
                        f"entity versus entity: which was {{event}} {adj}?",
                        f"which of entity and entity was {{event}} {adj}?")]

PATTERNS["gap"].extend([
    "compute the difference in atomic numbers of entity and entity",
    "entity or entity: what is their atomic number gap?",
    "difference in atomic numbers: entity versus entity",
    "by how much do the atomic numbers of entity and entity differ?",
])
for label, adjectives in (("higher", ("greater","larger","higher")), ("lower", ("lower","smaller"))):
    for adj in adjectives:
        PATTERNS[label].extend([f"entity or entity: which one has the {adj} atomic number?",
                                f"identify the element whose atomic number is {adj}: entity vs entity"])
        PATTERNS[label+"_symbol"].extend([
            f"give the symbol of the element having the {adj} atomic number out of entity and entity",
            f"choose the {adj} atomic number from entity and entity and return its symbol",
            f"entity vs entity: chemical symbol of the element with {adj} atomic number",
        ])


def exercises(seed, n):
    rng = random.Random(seed)
    texts, labels = [], []
    for i in range(n):
        op = rng.choice(OPS)
        event = rng.choice(["published", "discovered"])
        prompt = rng.choice(PATTERNS[op]).format(event=event)
        prompt = prompt.replace("entity and entity", rng.choice(["entity and entity", "entity versus entity",
                                                                  "entity or entity", "entity vs entity"]))
        text = rng.choice(["", "Please ", "Tell me ", "Can you say "])+prompt
        texts.append(text + rng.choice(["", " Give a short answer.", " Answer briefly."]))
        labels.append(OPS.index(op))
    return texts, labels


def attach(model, opt, state):
    module = Transfer().to(next(model.parameters()).device)
    model.workspace.transfer = module
    opt.add_param_group(dict(params=list(module.parameters()), lr=.00015))
    state["config"]["transfer"] = True
    return module


def fit(model, folder):
    ws = model.workspace
    module = ws.transfer
    module.register(curriculum(folder))
    texts, labels = exercises(195, 4800)
    x = encode(texts, "cuda")
    y = torch.tensor(labels, device="cuda")
    optimizer = torch.optim.AdamW(module.parameters(), lr=.008)
    for _ in range(420):
        ix = torch.randint(len(y), (96,), device=x.device)
        loss = F.cross_entropy(module.program(x[ix]), y[ix])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    prompts, expected = exercises(482, 512)
    with torch.no_grad():
        predicted = module.program(encode(prompts, "cuda")).argmax(1)
        correct = int(predicted.eq(torch.tensor(expected, device="cuda")).sum())
    print("operation validation", correct, "of 512, template family shared", flush=True)
    if correct < 490:
        raise ValueError("Operation classifier failed validation")
