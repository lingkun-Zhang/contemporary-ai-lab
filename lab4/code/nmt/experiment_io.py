"""Shared IO helpers and two-sided exact seed sign test."""
import csv
import math
import hashlib
import json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_csv(file, rows):
    tmp = file.with_suffix(".pending")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def save_json(file, record):
    import json
    tmp = file.with_suffix(".pending")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(file)


def sign_p(values):
    """Two-sided exact sign test excluding ties. Seeds, not sentences."""
    pos = sum(v>1e-12 for v in values)
    neg = sum(v< -1e-12 for v in values)
    n = pos+neg
    return min(1.,2*sum(math.comb(n,k) for k in range(min(pos,neg)+1))/2**n)
