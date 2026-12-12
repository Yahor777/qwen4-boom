#!/usr/bin/env python3
"""Document-disjoint calibration corpus builder for Devin2 compression pilot.

Each document is an indivisible unit assigned wholly to train/val/test.
Domains mirror phase8 independent domains: english, russian, polish,
python_code, math, json_tool. Sources: wikipedia articles (new titles,
disjoint from phase2b/phase8 titles), qwen4-boom experiment sources
written after phase8, fresh math word problems generated with fixed seed.
"""
import json, urllib.parse, urllib.request, hashlib, random, time
from pathlib import Path

OUT = Path('/home/ubuntu/work/devin2/corpus')
OUT.mkdir(parents=True, exist_ok=True)

def wiki(lang, title):
    q = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": "1",
        "titles": title, "format": "json", "redirects": "1"})
    url = f"https://{lang}.wikipedia.org/w/api.php?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4boom-devin2-research/0.1"})
    data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
    return next(iter(data["query"]["pages"].values())).get("extract", "")

# titles chosen disjoint from prior corpora (Marie Curie, Sankt-Peterburg, Moskva, phase2b titles)
SPECS = [
    ("english", "en", ["Photosynthesis", "Plate tectonics", "Ada Lovelace", "Suez Canal", "Photosphere", "Immanuel Kant"]),
    ("russian", "ru", ["Волга", "Достоевский, Фёдор Михайлович", "Транссибирская магистраль", "Периодическая таблица", "Куликовская битва", "Байкал"]),
    ("polish", "pl", ["Wisła", "Mikołaj Kopernik", "Kraków", "Solidarność (związek zawodowy)", "Tatry", "Adam Mickiewicz"]),
]

docs = []
for domain, lang, titles in SPECS:
    for t in titles:
        try:
            txt = wiki(lang, t)
        except Exception as e:
            print('wiki fail', lang, t, e)
            continue
        if len(txt) < 2000:
            print('short', lang, t, len(txt))
            continue
        docs.append({"domain": domain, "source": f"{lang}.wikipedia:{t}", "text": txt})
        print('ok', lang, t, len(txt))
        time.sleep(0.3)

# python code: use devin2-relevant tool sources not present in phase8 (created after)
pyfiles = []
root = Path('/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
for p in sorted(root.glob('pilot_*.py'))[:6]:
    pyfiles.append(f"\n# FILE: {p.name}\n" + p.read_text(errors='ignore'))
for i, chunk in enumerate(pyfiles):
    docs.append({"domain": "python_code", "source": f"runtime/boom_final/tools chunk{i}", "text": chunk})

# math: deterministic generated multi-step word problems + worked solutions style text
rng = random.Random(20261212)
math_docs = []
for i in range(6):
    lines = []
    for j in range(14):
        a, b, c = rng.randint(3, 40), rng.randint(3, 30), rng.randint(2, 12)
        kind = rng.choice(['work', 'ratio', 'percent', 'motion'])
        if kind == 'work':
            lines.append(f"Problem {j+1}: Machine A produces {a} parts per hour and machine B produces {b} parts per hour. "
                         f"They run together for {c} hours, but {rng.randint(2,15)}% of parts are defective. "
                         f"Compute how many good parts remain and explain each step of the calculation.\n"
                         f"Solution: Together they produce {a}+{b}={a+b} parts per hour. In {c} hours that is {(a+b)*c} parts. "
                         f"We then subtract the defective percentage and round down to whole parts.")
        elif kind == 'ratio':
            lines.append(f"Problem {j+1}: A mixture contains water and salt in ratio {a}:{b}. If there are {c*10} grams of water, "
                         f"determine the mass of salt and the total mass, showing proportional reasoning step by step.\n"
                         f"Solution: Each water unit corresponds to {c*10}/{a} grams, so salt mass is that times {b}.")
        elif kind == 'percent':
            lines.append(f"Problem {j+1}: A price of {a*10} euros is increased by {b}% and then decreased by {c}%. "
                         f"Find the final price and explain why the result differs from the original price.\n"
                         f"Solution: After the increase the price is multiplied by 1.{b:02d}; the decrease then applies to the new value.")
        else:
            lines.append(f"Problem {j+1}: A train travels at {a*3} km/h for {c} hours, then at {b*4} km/h for {c-1 if c>1 else 1} hours. "
                         f"Compute the total distance and the average speed for the whole journey.\n"
                         f"Solution: Distance is speed times time for each segment; average speed is total distance over total time.")
    math_docs.append("\n\n".join(lines))
for i, txt in enumerate(math_docs):
    docs.append({"domain": "math", "source": f"generated-seed20261212-doc{i}", "text": txt})

# json/tool-use: synthetic structured records
jt = []
for i in range(4):
    recs = []
    for j in range(40):
        recs.append(json.dumps({"id": i*40+j, "tool": rng.choice(['search','calc','fetch','parse']),
            "args": {"q": f"query term {rng.randint(0,999)}", "limit": rng.randint(1,50)},
            "result": {"status": rng.choice(['ok','retry']), "latency_ms": rng.randint(5,900),
                       "items": [{"k": rng.randint(0,99), "v": round(rng.uniform(0,1),4)} for _ in range(3)]}}, ensure_ascii=False))
    docs.append({"domain": "json_tool", "source": f"synthetic-toollog-{i}", "text": "\n".join(recs)})

# assign each document wholly to train/val/test per domain with 60/20/20 split
out_docs = []
bydom = {}
for d in docs:
    bydom.setdefault(d['domain'], []).append(d)
for dom, ds in sorted(bydom.items()):
    rng2 = random.Random(hash(dom) & 0xffff)
    idx = list(range(len(ds)))
    rng2.shuffle(idx)
    n = len(ds)
    nt = max(1, round(n*0.2))
    nv = max(1, round(n*0.2))
    for k, i in enumerate(idx):
        split = 'test' if k < nt else ('val' if k < nt+nv else 'train')
        ds[i]['split'] = split
        out_docs.append(ds[i])

manifest = {"schema": "qwen4boom.devin2-corpus.v1", "created_utc": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            "rule": "document is indivisible split unit; train-only optimization; val selection; test untouched",
            "documents": []}
for i, d in enumerate(out_docs):
    did = f"doc{i:03d}"
    text = d['text']
    h = hashlib.sha256(text.encode()).hexdigest()
    (OUT / f"{did}.txt").write_text(text, encoding='utf-8')
    manifest['documents'].append({"id": did, "domain": d['domain'], "split": d['split'],
        "source": d['source'], "sha256": h, "chars": len(text)})
    print(did, d['domain'], d['split'], len(text), d['source'][:40])
(OUT / "CORPUS_MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
print('total docs', len(out_docs))
