"""Verify a first answer against explicit credits or birth years within one evidence scope."""
import re

from data_pipeline.evidence import normalize
from data_pipeline.typed_facts import key
from model_core.diagnosis import Cause,Claim,diagnose,reviewed
from model_core.predicate import resolve,role
from model_core.reasoning import Verdict


CREDITS = {"directed":"director","produced":"producer","wrote":"writer","composed the music for":"musicComposer"}
QUESTION = re.compile(r"who (directed|produced|wrote|composed the music for) (.{1,150})",re.I)
YEAR = re.compile(r"(?:what year|in which year) was (.{1,120}) born",re.I)
FIELD = {"directed":"director","produced":"producer","written":"writer","scored":"musicComposer"}


def request(question):
    q = question.strip().rstrip("?")
    if m:=YEAR.fullmatch(q):
        return m[1],"birthDate"
    if m:=QUESTION.fullmatch(q):
        return m[2],CREDITS[m[1].casefold()]
    return None


def decline(first,cause,action,options=()):
    alternatives = sorted(set(options))[:5]
    reason = action+(" ("+", ".join(alternatives)+")" if alternatives else "")
    return reviewed(first,Verdict(first.method,first.source,first.evidence,None,first.steps,reason),cause,action)


def verify(first,kind,claims,answers,head):
    proposal = first.render()["answer"]
    if proposal:
        proposal = proposal.strip().rstrip(".!?;")
    cause = diagnose(claims,kind,proposal,head)
    relevant = [c for c in claims if c.relation==kind]
    if cause==Cause.CONFLICT:
        return decline(first,cause,"withheld conflicting facts",[c.value for c in relevant])
    if cause==Cause.AMBIGUOUS:
        names = {c.subject for c in relevant}
        return decline(first,cause,"needs a qualifier",names if len(names)>1 else [c.value for c in relevant])
    if not relevant:
        return decline(first,Cause.MISSING,"requested relationship absent")
    if len({normalize(c.value) for c in relevant})!=1:
        return decline(first,Cause.AMBIGUOUS,"unresolved alternatives")
    replacement = answers[relevant[0]]
    if normalize(replacement.render()["answer"])!=normalize(relevant[0].value):
        raise ValueError("Claim does not match its source span")
    if cause==Cause.SUPPORTED and proposal and normalize(proposal)==normalize(relevant[0].value):
        return reviewed(first,replacement,cause,"verified requested relationship")
    if cause in (Cause.MISSING,Cause.REASONING):
        return reviewed(first,replacement,cause,"reselected explicit relationship")
    return decline(first,Cause.MISSING,"verification inconclusive")


def chronology(first,question,text,head):
    """Recompute the winner only when both premises have unique dates."""
    match = re.fullmatch(r"who was born (earlier|later|first)[,:]? (.{1,100}?) or (.{1,100})",
                         question.strip().rstrip("?"),re.I)
    if not match:
        return None
    if normalize(match[2])==normalize(match[3]):
        return decline(first,Cause.AMBIGUOUS,"comparison requires distinct people")
    dates = []
    for name in match.groups()[1:]:
        pattern = re.compile(r"(?:^|(?<=[.!?;\n]))\s*("+re.escape(name)+
                             r") was born in (\d{4})(?=[.!?;\n]|$)",re.I)
        hits = list(pattern.finditer(text))
        if not hits:
            return decline(first,Cause.MISSING,"missing birth year",[name])
        if len({m[2] for m in hits})>1:
            return decline(first,Cause.CONFLICT,"incompatible years for "+name,[m[2] for m in hits])
        dates.append(hits[0])
    if dates[0][2]==dates[1][2]:
        return decline(first,Cause.AMBIGUOUS,"equal years require finer dates")
    early,late = sorted(dates,key=lambda m:int(m[2]))
    winner,other = (late,early) if match[1].lower()=="later" else (early,late)
    relation = "birthOrder"
    claim = Claim("pair",relation,winner[1],"user")
    reverse = Claim("pair","reverse",other[1],"user")
    proof = Verdict("reader","user",text,winner.span(1),3,"compared explicit birth years")
    return verify(first,relation,[claim,reverse],{claim:proof},head)


def passage(first,question,text,head):
    query = request(question)
    if not query:
        return chronology(first,question,text,head) or first
    subject,kind = query
    # Only simple affirmative, singular statements. Leave other prose to the original reader.
    pattern = re.compile(r"(?:^|(?<=[.!?;\n]))\s*("+re.escape(subject)+
                         r"(?: \([^()\n]{1,50}\))?) (?:was|is) (?P<negative>not |never )?"
                         r"(?:(born) in (\d{4})|(directed|written|produced|scored) by "
                         r"([^\n.;!?]{1,90}?))(?=[.!?;\n]|$)",re.I)
    answers = {}
    denied = set()
    for i,m in enumerate(pattern.finditer(text)):
        field = "birthDate" if m[3] else FIELD[m[5].lower()]
        value = m[4] or m[6]
        if m["negative"]:
            if field==kind:
                denied.add((normalize(m[1]),normalize(value)))
            continue
        if field!=kind:
            continue
        if m[6] and (len(value)<2 or not re.fullmatch(r"[\w’\x27-]+(?: [\w’\x27-]+){0,5}(?: \([\w -]+\))?",value) or
                     re.search(r"\b(?:and|or|not|never|but|according|before|after|in|on|with|for|during)\b",value,re.I)):
            return decline(first,Cause.AMBIGUOUS,"could not isolate a single credit")
        if m[6] and (len(value.split()[-1])==1 and m.end()<len(text) and text[m.end()]=="."):
            return decline(first,Cause.AMBIGUOUS,"compound claim needs clarification")
        claim = Claim(normalize(m[1]),field,value,str(i))
        answers[claim] = Verdict("reader","user",text,m.span(4 if m[4] else 6),i+1,"verified statement")
    if any((c.subject,normalize(c.value)) in denied for c in answers):
        return decline(first,Cause.CONFLICT,"positive and negative statements disagree")
    if not answers:
        if denied or pattern.search(text):
            return decline(first,Cause.MISSING,"requested relationship absent")
        return first
    return verify(first,kind,list(answers),answers,head)


def credits(session,question,first):
    query = request(question)
    if not query or query[1] in ("writer","birthDate"):
        return first
    name,kind = query
    # Use an explicit year to separate remakes. Never assume the most popular title.
    qualifier = re.fullmatch(r"(?:the )?(\d{4}) (?:film|movie) (.+)",name,re.I)
    if qualifier:
        name = qualifier[2]
    rows = session.typed.execute("SELECT subject,kind,object FROM facts WHERE key=? LIMIT 201",
                                 (key(name),)).fetchall()
    if not rows or len(rows)>200:
        return first
    if qualifier:
        year = qualifier[1]
        titles = {title for title,body in session.archive.entries(name)
                  if re.search(r"\b"+year+r"\b[^.]{0,65}\bfilm\b",body[:180],re.I)}
        rows = [r for r in rows if r[0] in titles or re.search(r"\("+year+r" film\)$",r[0],re.I)]
        if not rows:
            return decline(first,Cause.MISSING,"no verified release year")
    elif "(" in name:
        rows = [r for r in rows if normalize(r[0])==normalize(name)]
    if not any(role(k)==kind for _,k,_ in rows):
        return first
    answers = {}
    for title,k,value in rows:
        claim = Claim(title,role(k),value,title)
        if role(k)==kind:
            answers[claim] = resolve([(title,k,value)],kind)
        else:
            answers[claim] = None
    return verify(first,kind,list(answers),answers,session.diagnosis)
