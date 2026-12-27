"""Compose a unique credit with a dated biography, preserving each supporting record."""
from datetime import date
import re
from urllib.parse import quote

from model_core.acquisition import unique_alias
from model_core.biography import MONTHS,dated_fact
from model_core.predicate import lookup
from model_core.reasoning import Verdict


MONTH = "(?:"+"|".join(MONTHS)+")"
DATE = rf"(?:\d{{1,2}} {MONTH} \d{{4}}|{MONTH} \d{{1,2}}, \d{{4}})"
BIRTH = re.compile(rf"\((?:[^()]{{1,75}}?;\s*)?(?:born ({DATE})|({DATE})\s*[–—-]\s*({DATE}))\)")
REQUEST = re.compile(r"(when|what year|in which year) was (?:the (director|author|producer|creator) of )?(.+?) born",re.I)


def parse_birth(text):
    m = BIRTH.search(text[:240])
    if not m or m.start()>130:
        return None
    value = m[1] or m[2]
    a,b,y = value.replace(",","").split()
    month,day = (b,a) if a.isdigit() else (a,b)
    try:
        return date(int(y),MONTHS.index(month)+1,int(day)),value
    except ValueError:
        return None


def missing(reason):
    return Verdict("linked","offline indexes","",None,0,reason)


def plan(session,question):
    request = REQUEST.fullmatch(question.strip().rstrip("?"))
    if not request:
        return None
    form,role,name = request.groups()
    archive = session.archive
    proof,sources = [],[]
    alias = unique_alias(archive.aliases,name)
    if alias and not any(t.casefold()==name.casefold() for t,_ in archive.entries(name)):
        proof.append(f"{name} redirects to {alias}")
        sources.append("https://dbpedia.org/resource/"+quote(name.replace(" ","_"),safe="()"))
        name = alias
    if role:
        credit = lookup(session.typed,f"Who is the {role} of {name}?",session.competition["predicate"])
        if not credit or not credit.bounds:
            return missing("credit missing or disputed")
        proof.append(credit.evidence)
        sources.append(credit.source)
        name = credit.render()["answer"]
    options = archive.entries(name)
    exact = [(t,b) for t,b in options if t.casefold()==name.casefold()]
    if len(exact)!=1:
        return dated_fact(session.library,question) or missing("no unique biography")
    title,body = exact[0]
    leads = [(body,"https://dbpedia.org/resource/"+quote(title.replace(" ","_"),safe="()"))]
    for db in (session.library,session.english):
        for text,url in db.execute("SELECT passage,url FROM docs WHERE title=? COLLATE NOCASE AND lead=1",
                                   (title,)):
            # Weak identity is insufficient to add support, but a contradictory
            # date on the same title must not be silently dropped.
            if archive.match(title,text)==title:
                leads.append((text,url))
            elif (other:=parse_birth(text)) and (primary:=parse_birth(body)) and other[0]!=primary[0]:
                refusal = missing("conflicting dates or ambiguous identity")
                if getattr(session,"diagnosis",None):
                    from model_core.diagnosis import Cause,reviewed
                    return reviewed(refusal,refusal,Cause.AMBIGUOUS,"verify identity before comparing dates")
                return refusal
    facts = [(parse_birth(text),text,url) for text,url in leads]
    dates = {fact[0] for fact,_,_ in facts if fact}
    if len(dates)>1:
        if getattr(session,"diagnosis",None):
            from model_core.diagnosis import Claim,diagnose,reviewed
            claims = [Claim(title,"birthDate",fact[0].isoformat(),url) for fact,_,url in facts if fact]
            cause = diagnose(claims,"birthDate",None,session.diagnosis)
            refusal = Verdict("linked"," | ".join(c.source for c in claims),
                              "\n".join(c.value for c in claims),None,len(claims),"disputed birth date")
            return reviewed(refusal,refusal,cause,"withheld incompatible dates")
        return missing("disputed birth date")
    if not dates:
        return dated_fact(session.library,question) or missing("birth date unavailable")
    offset = sum(len(part)+1 for part in proof)
    for fact,text,url in facts:
        if fact:
            proof.append(text[:240])
            sources.append(url)
    answer = next(fact[1] for fact,_,_ in facts if fact)
    if form.casefold()!="when":
        answer = answer[-4:]
    text = "\n".join(proof)
    start = text.index(answer,offset)
    return Verdict("linked"," | ".join(sources),text,(start,start+len(answer)),len(proof),
                   "source-linked birth date")
