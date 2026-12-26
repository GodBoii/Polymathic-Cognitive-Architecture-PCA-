"""Resolve named entities, follow explicit relations and require unambiguous results."""
from collections import defaultdict
import re

from data_pipeline.evidence import normalize
from model_core.reasoning import Verdict


def key(value):
    return normalize(value).removeprefix("the ")


class Reference:
    def __init__(self,data):
        self.places = data["places"]
        self.atoms = data["atoms"]
        self.names = defaultdict(set)
        self.cities = defaultdict(set)
        self.elements = {}
        for code,row in self.places.items():
            for label in [row["name"],row["official"],code]:
                self.names[key(label)].add(code)
            for city in row["capital"]:
                self.cities[key(city)].add(code)
        for n,row in self.atoms.items():
            for label in (row["name"],row["symbol"]):
                self.elements[key(label)] = n

    def resolve(self,entity,depth=0):
        if depth>3:
            return set()
        entity = key(entity)
        if entity in self.names:
            return self.names[entity]
        m = re.fullmatch(r"country (?:whose capital is|with (?:the )?capital) (.+)",entity)
        if m:
            return self.cities.get(key(m[1]),set())
        m = re.fullmatch(r"country (?:that )?borders (.+) and (.+)",entity)
        if m:
            left,right = [self.resolve(s,depth+1) for s in m.groups()]
            if len(left)==len(right)==1:
                a,b = [self.places[next(iter(s))] for s in (left,right)]
                return set(a["borders"]).intersection(b["borders"],self.places)
        return set()

    def plan(self,question):
        q = normalize(question)
        geo = "https://github.com/mledoze/countries"
        chem = "https://github.com/Bowserinator/Periodic-Table-JSON"
        def result(value,source,steps):
            text = str(value) if value is not None else ""
            return Verdict("reference",source,text,(0,len(text)) if text else None,steps,
                           "source checked" if text else "missing or ambiguous relation")

        m = re.fullmatch(r"(?:what is |what's |which is )?(?:the )?(capital(?: city)?|currency|region|area|languages) of (.+)",q)
        if m:
            codes = self.resolve(m[2])
            if len(codes)!=1:
                return result(None,geo,1) if codes or key(m[2]).startswith("country ") else None
            code = next(iter(codes))
            field = {"capital city":"capital","currency":"currencies"}.get(m[1],m[1])
            value = self.places[code][field]
            if isinstance(value,list):
                value = ", ".join(value)
            if field=="area" and value:
                value = f"{value:g} km²"
            return result(value,geo+"#"+code,1 if key(m[2]) in self.names else 2)

        m = re.fullmatch(r"(?:which|what) country (?:has (.+) as its capital|is (.+) the capital of)",q)
        if m:
            codes = self.cities.get(key(m[1] or m[2]),set())
            return result(self.places[next(iter(codes))]["name"] if len(codes)==1 else None,geo,1)

        m = re.fullmatch(r"which (?:country )?(?:has a larger area|is larger)(?:,|:)? (.+) or (.+)",q)
        if m:
            ids = [self.resolve(s) for s in m.groups()]
            if all(len(x)==1 for x in ids):
                a,b = [self.places[next(iter(x))] for x in ids]
                if a["area"] and b["area"] and a["area"]!=b["area"]:
                    return result(max((a,b),key=lambda r:r["area"])["name"],geo,3)
            return result(None,geo,2)

        m = re.fullmatch(r"(?:what is |what's )?(?:the )?(atomic number|chemical symbol|symbol|period|group) of (.+)",q)
        if m and key(m[2]) in self.elements:
            n = self.elements[key(m[2])]
            field = {"atomic number":"number","chemical symbol":"symbol"}.get(m[1],m[1])
            return result(self.atoms[n][field],chem+"#"+str(n),1)
        m = re.fullmatch(r"(?:which|what) element has (?:the )?(?:atomic number (\d+)|(\d+) protons)",q)
        if m:
            return result(self.atoms.get(int(m[1] or m[2]),{}).get("name"),chem,1)
        m = re.fullmatch(r"(?:which|what) element has (\d+) (more|fewer) protons? than (.+)",q)
        if m:
            n = self.elements.get(key(m[3]))
            if n is None:
                return result(None,chem,1)
            target = n+int(m[1])*(1 if m[2]=="more" else -1)
            return result(self.atoms.get(target,{}).get("name"),chem,3)
        return None
