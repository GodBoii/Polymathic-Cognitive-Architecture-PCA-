"""Ground dates and chronological comparisons in explicit encyclopedia lead records."""
from datetime import date
import re

from model_core.reasoning import Verdict


MONTHS = "January February March April May June July August September October November December".split()
DAY = r"\d{1,2} (?:"+"|".join(MONTHS)+r") \d{4}"
DATES = re.compile(rf"\((?:born )?({DAY})(?:\s*[–—-]\s*({DAY}))?\)")


def parse(value):
    day,month,year = value.split()
    return date(int(year),MONTHS.index(month)+1,int(day))


def biography(db,name):
    rows = db.execute("SELECT title,passage,url FROM docs WHERE title=? COLLATE NOCASE AND lead=1",
                      (name.strip(),)).fetchall()
    if len(rows)!=1:
        return None
    title,text,url = rows[0]
    matches = list(DATES.finditer(text[:240]))
    if len(matches)!=1:
        return None
    pair = matches[0]
    if not re.match(r"\s+(?:is|was)\s+(?:a|an|the)\b",text[pair.end():]):
        return None
    try:
        birth = parse(pair[1])
        death = parse(pair[2]) if pair[2] else None
    except ValueError:
        return None
    if death and (death<birth or death.year-birth.year>125):
        return None
    return title,text,url,pair,birth,death


def dated_fact(db,question):
    q = question.strip().rstrip("?")
    m = re.fullmatch(r"(when|what year|in what year|in which year) (?:was (.+?) born|did (.+?) die)",q,re.I)
    if m:
        record = biography(db,m[2] or m[3])
        if not record:
            return None
        _,text,url,pair,_,death = record
        if m[3] and death is None:
            return None
        a,b = pair.span(1 if m[2] else 2)
        if m[1].lower()!="when":
            a = b-4
        return Verdict("biography",url,text,(a,b),1,"date in article lead")
    m = re.fullmatch(r"how old was (.+?) (?:at death|when (?:he|she|they) died)",q,re.I)
    if m:
        record = biography(db,m[1])
        if not record or not record[-1]:
            return None
        name,text,url,pair,birth,death = record
        age = death.year-birth.year-int((death.month,death.day)<(birth.month,birth.day))
        value = str(age)
        return Verdict("biography",url,text+"\n"+value,(len(text)+1,len(text)+1+len(value)),2,
                       "completed years between reported dates")
    m = re.fullmatch(r"who was born (earlier|first|later)[,:]? (.+?) or (.+)",q,re.I)
    if not m:
        return None
    records = [biography(db,subject) for subject in m.groups()[1:]]
    if not all(records) or records[0][4]==records[1][4]:
        return None
    ordered = sorted(records,key=lambda r:r[4],reverse=m[1].casefold()=="later")
    text = "\n".join(r[0]+": "+str(r[4]) for r in ordered)
    return Verdict("chronology"," | ".join(r[2] for r in ordered),text,(0,len(ordered[0][0])),3,
                   "compared two reported birth dates")
