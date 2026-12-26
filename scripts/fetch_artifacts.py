"""Downloads the data and trained models of the thesis from Figshare and puts them where the scripts read them.

Figshare items (listed with their ids in artifacts/manifest.json):
  raw        data/                                          CSV logs (BPIC 2012, 2017, 2020), as used in the experiments
  processed  processed_datasets/full/                       output of preprocessing/processor_v2.py
  models     trained_models/full/                           trained LSTM and Transformer checkpoints

Each file is checked against the md5 that Figshare computed and the one stored in the manifest. Zips are extracted at the
repository root and deleted afterwards. Files that are already in place are skipped, so the script can be re-run safely.
Only the standard library is used.

Usage:
    python scripts/fetch_artifacts.py                                    # everything (about 550 MB)
    python scripts/fetch_artifacts.py --items processed models --datasets bpic12_a
    python scripts/fetch_artifacts.py --items processed --datasets bpic12_a --tasks next_activity
    python scripts/fetch_artifacts.py --dry-run                          # lists what would be downloaded

Items that are not published yet (drafts) need a personal Figshare token in the FIGSHARE_TOKEN environment variable.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(REPO, "artifacts", "manifest.json")
API = "https://api.figshare.com/v2"
TOKEN_HOSTS = {"api.figshare.com", "ndownloader.figshare.com"}  # the token is only ever sent to these hosts
USER_AGENT = "thesis-ppm-xai-fetch"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def open_url(url, token = None, max_redirects = 5):
    """Opens url following redirects by hand, so the token is sent to Figshare only and never to the storage it redirects to."""
    opener = urllib.request.build_opener(_NoRedirect)
    for _ in range(max_redirects + 1):
        headers = {"User-Agent": USER_AGENT}
        if token and urllib.parse.urlparse(url).hostname in TOKEN_HOSTS:
            headers["Authorization"] = f"token {token}"
        try:
            return opener.open(urllib.request.Request(url, headers = headers), timeout = 60)
        except urllib.error.HTTPError as error:
            if error.code in (301, 302, 303, 307, 308) and error.headers.get("Location"):
                url = urllib.parse.urljoin(url, error.headers["Location"])
                continue
            raise
    raise RuntimeError("too many redirects")


def get_json(url, token):
    """(data, None) or (None, 'HTTP code + the message Figshare gives')."""
    try:
        with open_url(url, token) as response:
            return json.load(response), None
    except urllib.error.HTTPError as error:
        try:
            detail = json.load(error).get("message", "")
        except Exception:
            detail = ""
        return None, f"HTTP {error.code} {detail}".strip()


def remote_files(article_id, token, project_id = None):
    """{file name: {download_url, md5, size}} of a Figshare item: public first; with a token, also the account's draft."""
    attempts = [("public item", f"{API}/articles/{article_id}/files?limit=1000", False)]
    if token:
        attempts += [("your draft", f"{API}/account/articles/{article_id}/files?limit=1000", False),
                     ("your draft (details)", f"{API}/account/articles/{article_id}", True)]
        if project_id:
            attempts.append(("item of your project", f"{API}/account/projects/{project_id}/articles/{article_id}", True))
    errors = []
    for label, url, nested in attempts:
        data, error = get_json(url, token)
        if error is None:
            files = data["files"] if nested else data
            return {f["name"]: {"download_url": f["download_url"], "md5": f.get("computed_md5") or f.get("supplied_md5"),
                                "size": f["size"]} for f in files}
        errors.append(f"{label}: {error}")
    hint = "" if token else " If it is a draft, set FIGSHARE_TOKEN (a personal token) and retry."
    raise SystemExit(f"Could not read the Figshare item {article_id}.{hint}\n  " + "\n  ".join(errors))


def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, token, destination, expected_md5, expected_size):
    """Streams url to destination (through a .part file) and checks size and md5 before putting it in place."""
    os.makedirs(os.path.dirname(destination), exist_ok = True)
    digest = hashlib.md5()
    part = destination + ".part"
    size = 0
    with open_url(url, token) as response, open(part, "wb") as out:
        for block in iter(lambda: response.read(1 << 20), b""):
            out.write(block)
            digest.update(block)
            size += len(block)
    if size != expected_size or digest.hexdigest() != expected_md5:
        os.remove(part)
        raise RuntimeError(f"corrupt download of {os.path.basename(destination)}: got {size} bytes, md5 {digest.hexdigest()}")
    os.replace(part, destination)


def inside_repo(relative_path):
    target = os.path.realpath(os.path.join(REPO, relative_path))
    return target == REPO or target.startswith(REPO + os.sep)


def extract(zip_path, entry):
    base = entry["extract_to"]
    with zipfile.ZipFile(zip_path) as z:
        for member in z.infolist():
            if not inside_repo(os.path.join(base, member.filename)):
                raise RuntimeError(f"unsafe path in {entry['name']}: {member.filename}")
        z.extractall(os.path.join(REPO, base))
    for member in entry["members"]:
        path = os.path.join(REPO, base, member["path"])
        if not os.path.exists(path) or os.path.getsize(path) != member["size"]:
            raise RuntimeError(f"{member['path']} is missing or has a wrong size after extracting {entry['name']}")


def is_present(entry):
    """Already in place: raw files by md5, zips by the presence and size of every file they contain."""
    if not entry["zip"]:
        path = os.path.join(REPO, entry["extract_to"], entry["name"])
        return os.path.exists(path) and os.path.getsize(path) == entry["size"] and md5_of(path) == entry["md5"]
    return all(os.path.exists(os.path.join(REPO, entry["extract_to"], m["path"]))
               and os.path.getsize(os.path.join(REPO, entry["extract_to"], m["path"])) == m["size"] for m in entry["members"])


def selected(entry, datasets, tasks):
    if datasets and entry.get("dataset") not in datasets:
        return False
    if tasks and entry.get("task") is not None and entry["task"] not in tasks:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    parser.add_argument("--items", nargs = "+", choices = ["raw", "processed", "models", "sensitivity"],
                        help = "default: raw, processed and models")
    parser.add_argument("--datasets", nargs = "+", help = "e.g. bpic12_a bpic17_complete (raw: only the filtered CSV of each dataset)")
    parser.add_argument("--tasks", nargs = "+", choices = ["next_activity", "remaining_time"])
    parser.add_argument("--dry-run", action = "store_true", help = "list what would be downloaded and stop")
    parser.add_argument("--force", action = "store_true", help = "download even if the files are already in place")
    args = parser.parse_args()

    token = os.environ.get("FIGSHARE_TOKEN")
    with open(MANIFEST) as f:
        manifest = json.load(f)

    failures = 0
    for item in args.items or ["raw", "processed", "models"]:
        spec = manifest["items"].get(item)
        if spec is None:
            print(f"[{item}] not in the manifest, skipped")
            continue
        if not spec.get("figshare_id"):
            print(f"[{item}] no Figshare id in the manifest yet, skipped")
            continue
        entries = [e for e in spec["files"] if selected(e, args.datasets, args.tasks)]
        pending = [e for e in entries if args.force or not is_present(e)]
        print(f"[{item}] {len(entries)} files selected, {len(entries) - len(pending)} already in place, {len(pending)} to download "
              f"({sum(e['size'] for e in pending) / 1e6:.1f} MB)")
        if args.dry_run or not pending:
            for e in pending:
                print(f"    would download {e['name']}")
            continue

        remote = remote_files(spec["figshare_id"], token, manifest.get("figshare_project_id"))
        for e in pending:
            try:
                info = remote.get(e["name"])
                if info is None:
                    raise RuntimeError("not found in the Figshare item")
                if info["md5"] != e["md5"] or info["size"] != e["size"]:
                    raise RuntimeError("the file in Figshare differs from the manifest (md5 or size); was it re-uploaded?")
                target = os.path.join(tempfile.gettempdir(), "thesis_ppm_xai_" + e["name"]) if e["zip"] \
                    else os.path.join(REPO, e["extract_to"], e["name"])
                download(info["download_url"], token, target, e["md5"], e["size"])
                if e["zip"]:
                    try:
                        extract(target, e)
                    finally:
                        os.remove(target)
                print(f"    ok  {e['name']}")
            except Exception as error:  # keep going: a re-run only retries what failed
                failures += 1
                print(f"    FAILED  {e['name']}: {error}")

    print("\nDone." if not failures else f"\nDone with {failures} failed file(s); run the same command again to retry them.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
