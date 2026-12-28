"""Bind supported question forms to a sequence of source-checked lookups."""
from dataclasses import dataclass
import re
from urllib.parse import quote

from data_pipeline.typed_facts import key
from model_core.library import open_index


@dataclass(frozen=True)
class Plan:
    subject: str
    steps: tuple


CREDITS = {"director":"director","author":"author","producer":"producer",
           "creator":"creator","composer":"musicComposer","founder":"founder"}
LOCAL = {"director":"directed_by","author":"written_by","birthYear":"birth_year",
         "deathYear":"death_year","birthPlace":"born_in","deathPlace":"died_in",
         "founder":"founded_by","location":"located_in"}
FIELDS = {"birthYear":"birthDate","deathYear":"deathDate","releaseYear":"releaseDate",
          "foundingYear":"foundingDate","birthName":"birthName"}
FORMS = (
    ("who directed (.+)","director"),
    ("who wrote (.+)","author"),
    ("who (?:sings|sang) (.+)","artist"),
    ("who founded (.+)","founder"),
    ("who created (.+)","creator"),
    ("who (?:is|was) (.+?) married to","spouse"),
    ("what is the capital (?:city )?of (.+)","capital"),
    ("where was (.+) born","birthPlace"),
    ("where did (.+) die","deathPlace"),
    ("(?:in )?what year was (.+) born","birthYear"),
    ("(?:in )?what year did (.+) die","deathYear"),
    ("(?:in )?what year was (.+) (?:founded|established)","foundingYear"),
    ("(?:in )?what year (?:was (.+) released|did (.+) come out)","releaseYear"),
    ("what (?:is|was) (.+?)(?:'s|’s) (?:real|birth) name","birthName"),
)


def plan(q):
    text = " ".join(q.strip().rstrip("?").split())
    role = r"(?:the )?(director|author|producer|creator|composer|founder) of (.+)"
    match = re.fullmatch(r"who (?:is|was) "+role,text,re.I)
    if match:
        return Plan(match[2],(CREDITS[match[1].lower()],))
    for pattern,field in FORMS:
        m = re.fullmatch(pattern,text,re.I)
        if m:
            name = next(s for s in m.groups() if s)
            nested = re.fullmatch(role,name,re.I)
            if nested:
                return Plan(nested[2],(CREDITS[nested[1].lower()],field))
            return Plan(name,(field,))
    return None


class Facts:
    def __init__(self,root):
        self.local = open_index(root/"native/facts.sqlite")
        self.objects = open_index(root/"library/typed.sqlite")
        self.dates = open_index(root/"library/dates_index.sqlite")

    def close(self):
        for db in (self.local,self.objects,self.dates):
            db.close()

    def links(self,subject,field,exact):
        if field in LOCAL:
            for title,value,proof,url in self.local.execute(
                    "SELECT subject,value,proof,url FROM facts WHERE subject=? AND kind=?",
                    (subject,LOCAL[field])):
                if not exact or title==subject:
                    yield title,value,proof,url
        db = self.dates if field in FIELDS else self.objects
        relation = FIELDS.get(field,field)
        for title,value in db.execute(
                "SELECT subject,object FROM facts WHERE key=? AND kind=?",(key(subject),relation)):
            if (exact or "(" in subject) and title.casefold()!=subject.casefold():
                continue
            if exact and title!=subject:
                continue
            source = "https://dbpedia.org/resource/"+quote(title.replace(" ","_"),safe="()")
            display = value[:4] if field.endswith("Year") else value
            yield title,display,f"{title} [{relation}] {value}",source

    def execute(self,program):
        subject = program.subject
        history = []
        seen = {subject.casefold()}
        for field in program.steps:
            links = list(self.links(subject,field,bool(history)))
            values = {(name,value) for name,value,_,_ in links}
            if len(values)!=1:
                return dict(answer=None,reason="competing claims" if values else "missing link",
                            missing=[subject,field],steps=history)
            name,value = values.pop()
            if value.casefold() in seen:
                return dict(answer=None,reason="cycle",steps=history)
            seen.add(value.casefold())
            history.append(dict(subject=name,relation=field,value=value,
                                evidence=[dict(clause=p,source=u) for _,_,p,u in links]))
            subject = value
        return dict(answer=subject,reason="unique recorded path",steps=history)
