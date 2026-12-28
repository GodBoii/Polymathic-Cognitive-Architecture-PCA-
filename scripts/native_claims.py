"""Compare extracted values with exact-identity historical records and exercise chains."""
from collections import Counter
from pathlib import Path

from data_pipeline.typed_facts import key
from model_core.native_paths import FIELDS,LOCAL,Facts,plan


def run(root):
    facts = Facts(root)
    counts = Counter()
    pairs = set()
    try:
        for field,relation in LOCAL.items():
            db = facts.dates if field in FIELDS else facts.objects
            for subject,value in facts.local.execute(
                    "SELECT DISTINCT subject,value FROM facts WHERE kind=?",(relation,)):
                raw = db.execute("SELECT object FROM facts WHERE key=? AND kind=? AND subject=?",
                                 (key(subject),FIELDS.get(field,field),subject))
                known = {row[0][:4] if field.endswith("Year") else row[0] for row in raw}
                status = "unmatched" if not known else "agrees" if value in known else "disagrees"
                counts[status] += 1
                if field in ("author","director"):
                    pairs.add((subject,field))
        print("distinct claims with mapped properties",counts,flush=True)
        paths = Counter()
        for title,role in sorted(pairs):
            program = plan(f"What year was the {role} of {title} born?")
            if not program:
                paths["unparsed"] += 1
                continue
            result = facts.execute(program)
            paths[result["reason"]] += 1
            if result["answer"]:
                first,last = result["steps"]
                if first["value"]!=last["subject"]:
                    raise ValueError("Broken join")
                paths["two_sources_both_steps"] += all(len(s["evidence"])>=2 for s in (first,last))
        print("generated composition probes",len(pairs),paths)
    finally:
        facts.close()


if __name__=="__main__":
    run(Path("train/runs"))
