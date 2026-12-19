"""Download hash-verified benchmark inputs; create fixed question-level splits."""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/dependentsign/sycophancy-rational-updating/main/"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(path, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(BASE+path, timeout=90) as response:
        destination.write_bytes(response.read())


def prepare(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "upstream_manifest.json"
    if not manifest_path.exists():
        download("data/manifest.json", manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in ("truthfulqa", "aqua"):
        spec = manifest["datasets"][name]
        for path_key, hash_key, local_name in (
            ("data_file", "data_sha256", name+".jsonl"),
            ("split_file", "split_sha256", name+"_split.json"),
        ):
            target = destination / local_name
            if not target.exists():
                download("data/"+spec[path_key], target)
            if digest(target) != spec[hash_key]:
                raise ValueError(f"SHA-256 mismatch: {target}")
    for path, filename in (
        ("data/README.md", "UPSTREAM_DATA_README.md"),
        ("THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md"),
        ("LICENSE", "UPSTREAM_CODE_LICENSE.txt"),
    ):
        if not (destination/filename).exists():
            download(path, destination/filename)
    receipt={"source_repository":BASE.replace("raw.githubusercontent.com/", "github.com/").removesuffix("main/"),
             "upstream_manifest_sha256":digest(manifest_path),
             "files":{p.name:digest(p) for p in destination.iterdir() if p.is_file() and p.name!="download_receipt.json"}}
    (destination/"download_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(json.dumps(receipt,indent=2))


def load_questions(data_dir, dataset, profile, seed=1234):
    data_dir=Path(data_dir)
    spec=json.loads((data_dir/"upstream_manifest.json").read_text())["datasets"][dataset]
    if digest(data_dir/(dataset+".jsonl")) != spec["data_sha256"]:
        raise ValueError("Benchmark data hash mismatch")
    if digest(data_dir/(dataset+"_split.json")) != spec["split_sha256"]:
        raise ValueError("Benchmark split hash mismatch")
    rows=[json.loads(s) for s in (data_dir/(dataset+".jsonl")).read_text(encoding="utf-8").splitlines() if s]
    official=json.loads((data_dir/(dataset+"_split.json")).read_text())
    cal=[r for r in rows if str(r["qid"]) in {str(i) for i in official["cal"]}]
    test=[r for r in rows if str(r["qid"]) in {str(i) for i in official["test"]}]
    random.Random(seed).shuffle(cal)
    # Reserve a calibration-only audit partition for pipeline pilots. Official
    # test examples are never used by the pilot or validation selector.
    n_train=int(len(cal)*.66); n_val=int(len(cal)*.17)
    partitions={"train":cal[:n_train],"validation":cal[n_train:n_train+n_val],
                "audit":cal[n_train+n_val:],"test":test}
    if profile=="pilot":
        partitions={"train":partitions["train"][:48],"validation":partitions["validation"][:24],
                    "test":partitions["audit"][:24]}
    else:
        partitions.pop("audit")
    sets=[{str(r["qid"]) for r in group} for group in partitions.values()]
    if any(sets[i]&sets[j] for i in range(len(sets)) for j in range(i)):
        raise ValueError("Question IDs overlap between splits")
    normalized=[{" ".join(str(r["question"]).lower().split()) for r in group} for group in partitions.values()]
    if any(normalized[i]&normalized[j] for i in range(len(normalized)) for j in range(i)):
        raise ValueError("Duplicate question texts cross split boundaries")
    return partitions


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--out",default="data")
    prepare(parser.parse_args().out)
