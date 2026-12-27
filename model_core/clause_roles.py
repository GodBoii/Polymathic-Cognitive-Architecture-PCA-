"""Learn the role of a named span from its local clause, independent of the entity name."""
import re

from model_core.predicate import classify
from model_core.reasoning import Verdict

PERSON = re.compile(r"\b[A-Z][\w'’-]+(?: (?:[A-Z][\w'’-]+|[A-Z]\.|de|van)){1,4}\b")
NEGATIVE = re.compile(r"\b(?:not|never|neither|rumoured|allegedly|instead|uncredited)\b",re.I)


def contexts(text):
    for hit in PERSON.finditer(text):
        left = re.split(r"[.;!?\n]",text[:hit.start()])[-1]
        before = re.findall(r"[a-z]+",left.casefold())[-7:]
        if not before or NEGATIVE.search(left):
            continue
        after = re.findall(r"[a-z]+",text[hit.end():hit.end()+35].casefold())[:2]
        yield hit.span()," ".join(before+["entity"]+after)


def roles(text,model):
    items = list(contexts(text))
    if not items:
        return []
    probs = classify([q for _,q in items],model)
    results = []
    for (span,_),p in zip(items,probs):
        score,i = p.max(0)
        kind = model["labels"][int(i)]
        if kind!="unknown" and score>=model["threshold"]:
            results.append((kind,span,float(score)))
    return results


def from_lead(db,question,models):
    """Seek a missing creative credit only in the exact article's opening sentence."""
    match = re.fullmatch(r"(who (?:directed|produced|created|wrote|composed the music for|"
                         r"is the (?:director|author|producer|creator) of)) (.{2,180})",
                         question.strip().rstrip("?"),re.I)
    if not match or NEGATIVE.search(question):
        return None
    prompt,title = match.groups()
    classifier = models["predicate"]
    scores = classify([prompt.casefold()+" entity"],classifier)[0]
    kind = classifier["labels"][int(scores.argmax())]
    if scores.max()<classifier["threshold"] or kind=="unknown":
        return None
    rows = db.execute("SELECT passage,url FROM docs WHERE title=? COLLATE NOCASE AND lead=1",
                      (title,)).fetchall()
    if len(rows)!=1:
        return None
    text,url = rows[0]
    if not text.casefold().startswith(title.casefold()+" "):
        return None
    sentence = re.split(r"(?<=[.!?]) +(?=[A-Z])",text,maxsplit=1)[0]
    choices = [(span,score) for label,span,score in roles(sentence,models["clauses"])
               if label==kind and span[0]>len(title)]
    if len(choices)!=1:
        return None
    span,score = choices[0]
    if re.match(r"\s+(?:and|or)\b|,\s+[A-Z]",sentence[span[1]:]):
        return None
    return Verdict("library",url,sentence,span,1,"learned article role: "+kind,score)
