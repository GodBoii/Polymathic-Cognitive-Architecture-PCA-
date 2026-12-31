"""Require subject-aligned evidence before issuing a new claim. Treat copies as one witness."""
import re
from urllib.parse import unquote,urlsplit

from data_pipeline.evidence import normalize
from model_core.library import terms
from model_core.proof_workspace import clause,negative


def origin(url):
    parsed = urlsplit(url)
    resource = unquote(parsed.path.split("/")[-1]).replace("_"," ")
    if parsed.hostname in {"en.wikipedia.org","dbpedia.org"}:
        return "english",normalize(resource)
    return parsed.hostname,normalize(resource)


ROLE_CUES = {
    "author":r"writ(?:e|es|ten|ing)|wrote|author(?:ed)?|creat(?:or|ed)",
    "director":r"director|direct(?:ed|ing)?",
    "performer":r"play(?:s|ed)?|portray(?:s|ed)?|voic(?:e|ed)|cast|starred",
    "singer":r"sing(?:s|er)?|sang|sung|record(?:ed)?|perform(?:ed)?",
    "birth":r"birth(?:place)?|born",
    "death":r"died|death",
    "winner":r"win(?:ner)?|won",
    "release":r"release(?:d)?|premiered|aired",
    "place":r"located|situated",
}


def disputes(sentence,value,role):
    # Do not turn a denial about a different predicate into a veto.
    cues = ROLE_CUES.get(role)
    if not cues:
        return negative(sentence)
    for part in re.split(r"[,;]|\b(?:but|whereas|although)\b",sentence,flags=re.I):
        if normalize(value) in normalize(part) and negative(part) and re.search(
                r"\b(?:"+cues+r")\b",part,re.I):
            return True
    return False


def witnesses(value,docs,anchors,subject,role="open"):
    wanted = set(terms(subject)) or set(anchors)
    if not value or not wanted:
        return [],[]
    pattern = re.compile(r"(?<!\w)"+re.escape(value)+r"(?!\w)",re.I)
    seen,used = set(),set()
    support,opposition = [],[]
    for doc in docs:
        for hit in pattern.finditer(doc["context"]):
            sentence = clause(doc["context"],*hit.span())
            if len(sentence.split())<4 or len(sentence)>650:
                continue
            aligned = wanted.intersection(terms(doc["title"]+" "+sentence))
            if len(aligned)/len(wanted)<.67:
                continue
            source = origin(doc["source"])
            fingerprint = " ".join(re.findall(r"\w+",sentence.lower()))
            proof = dict(source=doc["source"],clause=sentence,title=doc["title"])
            if negative(sentence):
                if disputes(sentence,value,role):
                    opposition.append(proof)
            elif source not in seen and fingerprint not in used:
                seen.add(source)
                used.add(fingerprint)
                support.append(proof)
    return support,opposition


def guard(result,base,trace,intent):
    value = result["answer"]
    if not value or result.get("program") or (base.get("steps") and isinstance(base["steps"],list)):
        return result
    support,negative_rows = witnesses(value,trace["docs"],trace["anchors"],intent["subject"],trace.get("role","open"))
    if negative_rows:
        return dict(answer=None,reason="potential negative evidence",opposition=negative_rows[:2])
    if result.get("operation"):
        if not support and (result["role_score"]<.95 or value!=base["answer"]):
            return dict(answer=None,reason="unconfirmed inferred relationship")
    elif not support or (base["answer"] is None and len(support)<2):
        return dict(answer=None,reason="insufficient distinct witnesses")
    return dict(result,witnesses=support[:3])
