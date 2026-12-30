"""Rebuild processed snapshots from two pinned public Kaggle downloads."""

import csv
import hashlib
import io
import json
import re
import subprocess
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SETS = {
    "calls": (
        "mealss/call-transcripts-scam-determinations",
        "BETTER30.csv",
        "e129933cb9c908ba33881c9a5ec14d09b73d39e4f1055ad1a3f36ca9c37a6c40",
    ),
    "messages": (
        "narayanyadav/fraud-call-india-dataset",
        "fraud_call.file",
        "d659fa6e493f74ea8810c9f0d0a8886285f11f53d71d67998d3752ce0abacf41",
    ),
}


def clean(text):
    text = re.sub(r"\[[^\]]+\]", " TOKEN ", text)
    text = re.sub(r"\S+@\S+", " EMAIL ", text)
    text = re.sub(r"(?:https?://|www\.)\S+", " URL ", text, flags=re.I)
    text = re.sub(r"\+?\d(?:[ .()\-]*\d){3,}", " NUMBER ", text)
    return " ".join(text.replace("’", "'").split())


def fetch(name):
    slug, member, digest = SETS[name]
    path = ROOT / "raw" / (name + ".zip")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "2",
                "https://api.kaggle.com/v1/datasets/download/" + slug,
                "-o",
                str(path),
            ],
            check=True,
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(
            "Kaggle archive changed. Check the source version before updating the pinned hash."
        )
    with zipfile.ZipFile(path) as z:
        return z.read(member).decode("utf-8-sig")


def calls(src):
    grouped = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(src)):
        cid = row["CONVERSATION_ID"]
        grouped[cid][int(row["CONVERSATION_STEP"])] = (
            clean(row["TEXT"]),
            row["LABEL"].strip().lower(),
        )
    for cid, rows in grouped.items():
        turns = [rows[i] for i in sorted(rows)]
        if any(l == "scam" for _, l in turns):
            first = next(i for i, (_, l) in enumerate(turns, 1) if l == "scam")
        elif all(
            l in {"neutral", "legitimate", "slightly_suspicious"} for _, l in turns
        ) and any(l == "legitimate" for _, l in turns):
            first = None
        else:
            continue
        if int(cid) < 27:
            continue  # mixed, nested speakers and ambiguous labels in the early block
        yield dict(
            id="C" + cid,
            label=int(first is not None),
            first=first,
            turns=[
                dict(speaker="caller" if i % 2 else "customer", text=t)
                for i, (t, _) in enumerate(turns)
            ],
        )


def messages(src):
    unique = {}
    conflicts = set()
    for i, line in enumerate(src.splitlines()):
        label, _, text = line.partition("\t")
        text = clean(text)
        if not text or label not in ("normal", "fraud"):
            continue
        key = text.casefold()
        y = int(label == "fraud")
        if key in unique and unique[key]["label"] != y:
            conflicts.add(key)
        unique[key] = dict(id="M" + str(i), text=text, label=y)
    for k, v in unique.items():
        if k not in conflicts:
            yield v


if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)
    for name, fn in [("calls", calls), ("messages", messages)]:
        rows = list(fn(fetch(name)))
        print(name, len(rows), Counter(r["label"] for r in rows))
        (ROOT / "data" / (name + ".jsonl")).write_text(
            "".join(json.dumps(x) + "\n" for x in rows), encoding="utf8"
        )