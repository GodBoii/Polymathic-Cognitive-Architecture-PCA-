"""Resolve alternate names and fill missing title evidence without a network request."""
import re
from urllib.parse import quote

from data_pipeline.typed_facts import key
from model_core.entity_link import link
from model_core.library import STOP,open_index,terms
from model_core.researcher import usable


def unique_alias(db,name):
    rows = db.execute("SELECT DISTINCT value FROM entries WHERE key=? LIMIT 2",(name.casefold(),)).fetchall()
    if len(rows)==1 and rows[0][0].casefold()!=name.casefold():
        return rows[0][0]
    return None


def phrases(question):
    words = list(re.finditer(r"\w+",question))
    if len(words)>32:
        return
    for size in range(min(12,len(words)),0,-1):
        for i in range(len(words)-size+1):
            name = question[words[i].start():words[i+size-1].end()]
            if len(name)<3 or name.isnumeric() or not terms(name):
                continue
            if words[i][0].casefold() in STOP-{"a","the","an","i"}:
                continue
            yield name


class Archive:
    def __init__(self,folder,linker):
        self.linker = linker
        self.aliases = open_index(folder/"aliases.sqlite")
        try:
            self.articles = open_index(folder/"abstracts.sqlite")
        except Exception:
            self.aliases.close()
            raise

    def close(self):
        self.aliases.close()
        self.articles.close()

    def entries(self,name):
        rows = self.articles.execute("SELECT title,value FROM entries WHERE key=? LIMIT 33",
                                     (key(name),)).fetchall()
        return rows if len(rows)<=32 else []

    def match(self,name,anchor):
        rows = self.entries(name)
        return link(key(name),anchor,rows,self.linker)

    def expand(self,question,docs):
        """Find the longest mentions, then use existing leads to resolve homonyms."""
        wanted = set(terms(question))
        found = {}
        for name in phrases(question):
            alias = unique_alias(self.aliases,name)
            rows = self.entries(name)
            if alias and not any(t.casefold()==name.casefold() for t,_ in rows):
                extra = [(t,b) for t,b in self.entries(alias) if t==alias]
                if extra:
                    rows = extra
            if not rows:
                continue
            selected = set()
            if len(rows)>1:
                for doc in docs:
                    if key(doc["title"])==key(name):
                        label = link(key(name),doc["context"],rows,self.linker)
                        if label:
                            selected.add(label)
                if len(selected)>1:
                    continue
            for title,body in rows:
                if selected and title not in selected:
                    continue
                evidence = set(terms(name+" "+title+" "+body))
                coverage = len(wanted&evidence)/max(len(wanted),1)
                if coverage<.55:
                    continue
                rank = coverage+.12*len(terms(name))/max(len(wanted),1)+.05*bool(selected)
                url = "https://dbpedia.org/resource/"+quote(title.replace(" ","_"),safe="()")
                if url not in found or rank>found[url]["rank"]:
                    found[url] = dict(source=url,context=body,title=title,coverage=coverage,rank=rank,
                                      linked=bool(selected),mention=name)
            if len(found)>=4:
                break
        results = sorted(found.values(),key=lambda d:(-d["rank"],d["title"]))
        return usable(question,results)[:4]
