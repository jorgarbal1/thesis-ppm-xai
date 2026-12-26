"""Packs what goes to Figshare (raw CSVs, processed datasets, trained checkpoints) and writes artifacts/manifest.json.

Three items, one per Figshare item:
  raw        data/*.csv, uploaded as they are (nothing is zipped, only listed in the manifest with size and md5).
  processed  one zip per dataset x task with processed_datasets/full/<name>/.
  models     one zip per dataset x task with the LSTM and Transformer checkpoints of trained_models/full/<name>/.
  sensitivity  sensitivity_prefixes.zip (the prefix samples of the sensitivity study); only packed when asked for with --items.

Every zip keeps the path relative to the repository root, so unzipping it at the root puts each file where the scripts read it.
The manifest keeps size and md5 of each file (and the Figshare id of each item, once filled in by hand) for fetch_artifacts.py.

Usage:
    python scripts/pack_artifacts.py                        # all three items
    python scripts/pack_artifacts.py --items processed models
    python scripts/pack_artifacts.py --out DIR              # default artifacts/build (ignored by git)
"""
import argparse
import hashlib
import json
import os
import sys
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SWEEP = "full"
DATA_DIR = os.path.join(REPO, "data")
PROCESSED_ROOT = os.path.join(REPO, "processed_datasets", SWEEP)
MODELS_ROOT = os.path.join(REPO, "trained_models", SWEEP)
MANIFEST = os.path.join(REPO, "artifacts", "manifest.json")
TASKS = ("next_activity", "remaining_time")
FIXED_TIME = (2026, 1, 1, 0, 0, 0)  # same timestamp in every member, so packing the same files twice gives the same zip


def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_zip(zip_path, members):
    """members: list of (path inside the zip, absolute path of the file). Paths inside the zip use '/'."""
    os.makedirs(os.path.dirname(zip_path), exist_ok = True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for arcname, source in sorted(members):
            info = zipfile.ZipInfo(arcname, date_time = FIXED_TIME)
            info.external_attr = 0o644 << 16
            with open(source, "rb") as f:
                z.writestr(info, f.read(), compress_type = zipfile.ZIP_DEFLATED)


def files_under(directory, keep = lambda name: True):
    found = []
    for folder, _, names in os.walk(directory):
        found += [os.path.join(folder, n) for n in names if keep(n)]
    return sorted(found)


def arcname_of(path):
    return os.path.relpath(path, REPO).replace(os.sep, "/")


def dataset_task_names():
    """['bpic12_a_next_activity', ...]: every folder of the sweep except sensitivity_prefixes."""
    return sorted(n for n in os.listdir(PROCESSED_ROOT)
                  if n.endswith(TASKS) and os.path.isdir(os.path.join(PROCESSED_ROOT, n)))


def split_name(name):
    for task in TASKS:
        if name.endswith("_" + task):
            return name[:-len(task) - 1], task
    return None, None


def members_of(zip_path):
    """What is inside a zip, so that fetch_artifacts.py can tell whether it is already extracted."""
    with zipfile.ZipFile(zip_path) as z:
        return [{"path": i.filename, "size": i.file_size} for i in z.infolist()]


def describe(name, zipped, extract_to, path, **extra):
    return {"name": name, "size": os.path.getsize(path), "md5": md5_of(path), "zip": zipped, "extract_to": extract_to, **extra}


# dataset key (as in train_full_sweep_v2.py) each raw CSV feeds; bpic2012.csv and bpic2017.csv are the unfiltered parents
RAW_DATASET = {"bpic2012_complete.csv": "bpic12_complete", "bpic2012_A.csv": "bpic12_a", "bpic2012_WC.csv": "bpic12_wc",
               "bpic2017_complete.csv": "bpic17_complete", "bpic20_requestforpayment.csv": "bpic20_rfp",
               "bpic20_permitlog.csv": "bpic20_permit"}


def pack_raw():
    entries = []
    for path in files_under(DATA_DIR, lambda n: n.endswith(".csv")):
        entries.append(describe(os.path.basename(path), False, "data", path, dataset = RAW_DATASET.get(os.path.basename(path)),
                                task = None))
        print(f"[raw] {entries[-1]['name']}  {entries[-1]['size'] / 1e6:.1f} MB")
    return entries


def pack_processed(out_dir):
    entries = []
    for name in dataset_task_names():
        folder = os.path.join(PROCESSED_ROOT, name)
        members = [(arcname_of(p), p) for p in files_under(folder)]
        zip_path = os.path.join(out_dir, "processed", f"{name}.zip")
        write_zip(zip_path, members)
        dataset, task = split_name(name)
        entries.append(describe(f"{name}.zip", True, ".", zip_path, dataset = dataset, task = task, members = members_of(zip_path)))
        print(f"[processed] {name}.zip  {entries[-1]['size'] / 1e6:.1f} MB ({len(members)} files)")
    return entries


def pack_sensitivity(out_dir):
    prefixes = files_under(os.path.join(PROCESSED_ROOT, "sensitivity_prefixes"))
    zip_path = os.path.join(out_dir, "sensitivity", "sensitivity_prefixes.zip")
    write_zip(zip_path, [(arcname_of(p), p) for p in prefixes])
    entry = describe("sensitivity_prefixes.zip", True, ".", zip_path, dataset = None, task = None, members = members_of(zip_path))
    print(f"[sensitivity] sensitivity_prefixes.zip  {entry['size'] / 1e6:.1f} MB ({len(prefixes)} files)")
    return [entry]


def pack_models(out_dir):
    entries = []
    for name in dataset_task_names():
        folder = os.path.join(MODELS_ROOT, name)
        members = [(arcname_of(p), p) for p in files_under(folder, lambda n: n.endswith(".keras") and ".partial" not in n)]
        if not members:
            print(f"[models] {name}: no checkpoints, skipped")
            continue
        zip_path = os.path.join(out_dir, "models", f"{name}.zip")
        write_zip(zip_path, members)
        dataset, task = split_name(name)
        entries.append(describe(f"{name}.zip", True, ".", zip_path, dataset = dataset, task = task, members = members_of(zip_path)))
        print(f"[models] {name}.zip  {entries[-1]['size'] / 1e6:.1f} MB ({len(members)} checkpoints)")
    return entries


def main():
    parser = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    parser.add_argument("--items", nargs = "+", choices = ["raw", "processed", "models", "sensitivity"],
                        default = ["raw", "processed", "models"])
    parser.add_argument("--out", default = os.path.join(REPO, "artifacts", "build"))
    args = parser.parse_args()

    manifest = {"version": 1, "sweep": SWEEP, "items": {}}
    if os.path.exists(MANIFEST):
        with open(MANIFEST) as f:
            manifest = json.load(f)

    manifest["sweep"] = SWEEP
    packers = {"raw": pack_raw, "processed": lambda: pack_processed(args.out), "models": lambda: pack_models(args.out),
               "sensitivity": lambda: pack_sensitivity(args.out)}
    for item in args.items:
        previous = manifest["items"].get(item, {})
        manifest["items"][item] = {"figshare_id": previous.get("figshare_id"), "doi": previous.get("doi"),
                                   "files": packers[item]()}

    os.makedirs(os.path.dirname(MANIFEST), exist_ok = True)
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent = 2)
        f.write("\n")
    print(f"\nManifest written to {os.path.relpath(MANIFEST, REPO)}; zips in {os.path.relpath(args.out, REPO)}/")


if __name__ == "__main__":
    sys.exit(main())
