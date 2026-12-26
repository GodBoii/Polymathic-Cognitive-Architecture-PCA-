"""Keep two attributed reference sources separate from scored QA examples."""
import json

from data_pipeline.omni_fetch import fetch


SOURCES = (
    ("mledoze/countries","countries.json","58b5c76bfe021f534144a50b6df800f153182d83e0db053d846208afc8b0ff62"),
    ("Bowserinator/Periodic-Table-JSON","PeriodicTableJSON.json",
     "e34d5ea4c20c3fd5c51cef52360d1527e4fbdcaebc141f3b74f4dabd3d910638"),
)


def build(root):
    root.mkdir(exist_ok=True,parents=True)
    data = []
    for source,name,digest in SOURCES:
        path = fetch(f"https://raw.githubusercontent.com/{source}/master/{name}",root/name,digest)
        data.append(json.loads(path.read_text(encoding="utf8")))
    countries,elements = data
    places = {}
    for row in countries:
        code = row["cca3"]
        if code in places:
            raise ValueError(f"Duplicate territory {code}")
        places[code] = dict(name=row["name"]["common"], official=row["name"]["official"],
                            capital=row["capital"], region=row["region"], borders=row["borders"],
                            area=row["area"], languages=list(row["languages"].values()),
                            currencies=[v["name"] for v in row["currencies"].values()])
    atoms = {r["number"]:{key:r[key] for key in ("name","symbol","number","period","group")}
             for r in elements["elements"] if 1<=r["number"]<=118}
    if set(atoms)!=set(range(1,119)) or len(places)!=250:
        raise ValueError("Incomplete reference tables")
    return dict(places=places,atoms=atoms,
                attribution=["mledoze/countries ODbL 1.0","Bowserinator/Periodic-Table-JSON CC BY-SA 3.0"])
