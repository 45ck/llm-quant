"""Check the discovery register. Scientific review remains separate."""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "proposal",
    "observed_interaction",
    "independent_reproduction",
    "mechanism_and_falsification",
    "held_out_observations",
    "controlled_intervention",
    "repeated_net_benefit",
]
FIELDS = "question test decision unit base metric stop use".split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def meaningful(value):
    return isinstance(value, str) and len(value.strip()) >= 6 and value.strip().lower() not in {
        "unknown", "pending", "placeholder", "todo later", "not applicable"
    }


def evidence(item, seen):
    file = ROOT / item["file"]
    require(file.resolve().is_relative_to(ROOT / "evidence"), "outside evidence")
    data = file.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    require(len(data.strip()) > 20 and digest == item["sha256"], "missing or changed evidence")
    require(digest not in seen, "reused evidence")
    seen.add(digest)
    for key in ("result", "limits", "reviewer", "reproduce"):
        require(meaningful(item[key]), key)


def validate(record):
    for key in FIELDS:
        require(meaningful(record[key]), key)
    require(re.fullmatch(r"DISC-[0-9]{3,}", record["id"]), "identifier")
    require(type(record["issue"]) is int and record["issue"] > 0, "issue")
    grade = record["grade"]
    require(type(grade) is int and 0 <= grade <= 6, "grade")
    status = record["status"]
    require(status in {"proposed", "investigating", "rejected", "inconclusive", "withdrawn", "supported"}, "status")
    require(status != "proposed" or grade == 0, "proposal grade")
    require(status != "supported" or grade == 6, "unsupported application")
    seen = set()
    if status in {"rejected", "inconclusive", "withdrawn"}:
        evidence(record["disposition"], seen)
    require(set(record["evidence"]) == set(STEPS[1:grade + 1]), "missing or extra stage")
    for step in STEPS[1:grade + 1]:
        evidence(record["evidence"][step], seen)


def main():
    records = json.loads((ROOT / "register.json").read_text(encoding="utf8"))
    require(isinstance(records, list) and records, "empty register")
    ids = set()
    for record in records:
        validate(record)
        require(record["id"] not in ids, "duplicate identifier")
        ids.add(record["id"])
    require("DISC-001" in ids, "missing original proposal")
    for name in ("README.md", "AGENTS.md"):
        require("emergence/README.md" in (ROOT.parent / name).read_text(encoding="utf8"), name)
    print(f"Checked {len(ids)} discovery records. Evidence structure only.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as error:
        sys.exit(f"Invalid discovery record: {error}")
