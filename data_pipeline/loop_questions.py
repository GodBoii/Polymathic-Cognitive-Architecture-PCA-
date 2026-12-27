"""Compositional relation programs. Split entire relation paths before rendering questions."""
from itertools import product
import random
import re

import torch


ROLES = {
    "director":("director","film director"),
    "musicComposer":("composer","music composer"),
    "author":("author","book author"),
    "producer":("producer","film producer"),
    "creator":("creator","original creator"),
    "developer":("developer","game developer"),
}
PEOPLE = {"spouse":("spouse","marriage partner"),"parent":("parent","parent")}
FIELDS = {
    "birthDate":("birth date","date of birth"),
    "deathDate":("death date","date of death"),
    "birthName":("birth name","name at birth"),
    "birthPlace":("birthplace","place of birth"),
    "deathPlace":("death place","place of death"),
    "almaMater":("alma mater","educational institution"),
    "occupation":("occupation","profession"),
    "nationality":("nationality","nationality"),
}
DATES = {"foundingDate":("founding date","date of founding"),
         "releaseDate":("release date","date of release")}
NAMES = {**ROLES,**PEOPLE,**FIELDS,**DATES}
LABELS = ("stop",*NAMES,"unknown")
PREFIXES = ("what is","what was","tell me","give me","which is")
VOCAB = {word:i+1 for i,word in enumerate(sorted(set(
    (" ".join([*PREFIXES,"who when where did was the of entity born die died and how why many",
               *(p for pair in NAMES.values() for p in pair)])).split())))}


def encode(question):
    words = question.casefold().strip().rstrip("?").split()
    if not words or len(words)>36 or any(w not in VOCAB for w in words):
        raise ValueError("Unsupported relation wording")
    return torch.tensor([VOCAB[w] for w in words])


def programs():
    basic = [(k,) for k in NAMES]
    two = list(product((*ROLES,*PEOPLE),FIELDS))+list(product(ROLES,PEOPLE))
    three = list(product(ROLES,PEOPLE,FIELDS))
    random.Random(719).shuffle(two)
    random.Random(721).shuffle(three)
    return basic+two[20:]+three[32:],two[:10]+three[:16],two[10:20]+three[16:32]


def render(path,rng):
    subject = "entity"
    for relation in path[:-1]:
        subject = "the "+rng.choice(NAMES[relation])+" of "+subject
    field = path[-1]
    if field in ("birthDate","birthPlace","deathDate","deathPlace") and rng.random()<.45:
        prefix = "when" if field.endswith("Date") else "where"
        return prefix+(" was "+subject+" born" if field.startswith("birth") else " did "+subject+" die")
    prefix = "who is" if field in ROLES or field in PEOPLE else rng.choice(PREFIXES)
    return prefix+" the "+rng.choice(NAMES[field])+" of "+subject


def dataset(paths,seed,count):
    rng = random.Random(seed)
    rows = {}
    for path in paths:
        for _ in range(count):
            text = render(path,rng)
            target = tuple(LABELS.index(k) for k in path)+(0,)*(4-len(path))
            if rows.setdefault(text,target)!=target:
                raise ValueError("Ambiguous training question")
    return rows


def mask_subject(question):
    # Remove only a recognized prefix. Titles can themselves contain "of".
    q = " ".join(question.strip().rstrip("?").split())
    fields = "|".join(re.escape(p) for pair in NAMES.values() for p in pair)
    links = "|".join(re.escape(p) for pair in {**ROLES,**PEOPLE}.values() for p in pair)
    chain = rf"(?:the (?:{links}) of ){{0,2}}"
    patterns = (rf"((?:{'|'.join(PREFIXES)}|who is) the (?:{fields}) of {chain})(.+)()",
                rf"((?:when|where) was {chain})(.+)( born)",
                rf"((?:when|where) did {chain})(.+)( die)")
    for pattern in patterns:
        m = re.fullmatch(pattern,q,re.I)
        if m and not re.match(rf"the (?:{links}) of ",m[2],re.I):
            return m[2],encode(m[1]+"entity"+m[3])
    return None
