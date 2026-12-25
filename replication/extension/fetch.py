"""Cache a source file only if its Git object ID agrees with the manifest.

See the replication guide for the source files and execution order.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, time, urllib.request, sys

root = Path(__file__).resolve().parent
tree = json.loads((root / "tree.json").read_text())
items = [x for x in tree["tree"] if x["type"] == "blob"]


def fetch(item):
    """Cache a source file only if its Git object ID agrees with the manifest.

    Args:
        item: Blob entry from the pinned Git tree.
    """
    p = item["path"]
    dest = root / "cache" / p

    def valid(b):
        """Check Git blob identity including the length prefix.

        Args:
            b: Candidate blob bytes.

        Returns:
            True if the file matches the pinned blob.
        """
        return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest() == item["sha"]

    # A partial download must never count as a cache hit.
    if dest.exists() and valid(dest.read_bytes()):
        return
    url = (
        "https://raw.githubusercontent.com/Mr-Capybara/CHIEF/"
        + tree["sha"]
        + "/"
        + urllib.parse.quote(p)
    )
    for attempt in range(4):
        try:
            b = urllib.request.urlopen(url, timeout=65).read()
            assert valid(b)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(0.5 + attempt)


if __name__ == "__main__":
    tau = [x for x in items if x["path"].startswith("data/tau2benchsub_400/")]
    extras = [
        x
        for x in items
        if x["path"].endswith(
            (
                "_012120_with_failed7_rerun.jsonl",
                "evaluate_chief_tau2bench_step_accuracy.py",
                "README.md",
            )
        )
        and ("/" not in x["path"] or "failed7_rerun.jsonl" in x["path"])
    ]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for _ in pool.map(fetch, tau[:1] + extras + tau[1:]):
            pass
    print("verified", len(tau), "tau trajectories and", len(extras), "sources")
