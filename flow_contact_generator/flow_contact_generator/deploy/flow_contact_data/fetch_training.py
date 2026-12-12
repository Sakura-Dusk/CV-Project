"""Fetch the final four-field training NPZs from a gpu15 run into one flat directory."""
import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import zipfile

import numpy as np

BASE = "/NAS2020/Datasets/DMGroup/bojuzhang/pusht_flow_contact_data"
SCORE = "logit_T0.40_c0.90"
# Only these named files from committed scenes enter the SSH stream.
PACK = """
import hashlib, json, re, sys, zipfile
from pathlib import Path
data, score = Path(sys.argv[1]), sys.argv[2]
known = json.load(sys.stdin)
if sys.argv[3] == 'committed':
    meta = json.loads((data / 'run.json').read_text())
    # The batch collector publishes each completed scene by directory rename.
    # Stop at the first gap because parallel workers commit out of order.
    ids = []
    while (data / ('sample_%03d' % len(ids)) / 'scene.json').is_file():
        ids.append('sample_%03d' % len(ids))
else:
    meta = json.loads((data / 'manifest.json').read_text())
    ids = [r['id'] for r in meta['samples']]
if meta['score_configs'].get(score) != {'kind':'logit', 'T':0.4, 'c':0.9}:
    raise ValueError('Run has no final T=0.4, c=0.9 training labels')
if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r'sample_[0-9]+', s) for s in ids):
    raise ValueError('Invalid scene list')
if known.keys() - set(ids):
    raise ValueError('Destination contains scenes outside this run')
with zipfile.ZipFile(sys.stdout.buffer, 'w') as archive:
    for scene in ids:
        payload = (data / scene / (score + '.npz')).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if scene in known:
            if known[scene] != digest:
                raise ValueError('Local sample conflicts with server: ' + scene)
            continue
        member = zipfile.ZipInfo(scene + '.npz')
        member.comment = digest.encode()
        archive.writestr(member, payload)
"""


def check_npz(payload):
    shapes = dict(points_local=(256, 2), normals_local=(256, 2),
                  flow_ref=(256, 2), contact_score=(256,))
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        if sorted(z.files) != sorted(shapes):
            raise ValueError("Unexpected training fields")
        for key, shape in shapes.items():
            a = z[key]
            if a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid training array: {key}")
            if key == "contact_score" and ((a < 0).any() or (a > 1).any()):
                raise ValueError("Contact score outside [0,1]")


def fetch(job, out, *, committed=False):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", job):
        raise ValueError("Pass the server run directory name")
    out.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        known = {}
        for path in out.iterdir():
            if path.is_symlink() or not path.is_file() or not re.fullmatch(r"sample_[0-9]+\.npz", path.name):
                raise ValueError(f"Choose an NPZ-only output directory; found {path}")
            known[path.stem] = hashlib.sha256(path.read_bytes()).hexdigest()
        cmd = shlex.join(["python3", "-c", PACK, f"{BASE}/{job}/data", SCORE,
                          "committed" if committed else "manifest"])
        with tempfile.TemporaryFile(dir=out.parent) as stream, tempfile.TemporaryDirectory(dir=out.parent) as temp:
            subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "UpdateHostKeys=no",
                            "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "gpu15", cmd],
                           input=json.dumps(known).encode(), stdout=stream, check=True)
            stage = Path(temp)
            with zipfile.ZipFile(stream) as archive:
                for entry in archive.infolist():
                    if not re.fullmatch(r"sample_[0-9]+\.npz", entry.filename):
                        raise ValueError(f"Unexpected transfer member: {entry.filename}")
                    payload = archive.read(entry)
                    if hashlib.sha256(payload).hexdigest().encode() != entry.comment:
                        raise ValueError(f"SHA-256 mismatch: {entry.filename}")
                    check_npz(payload)
                    with (stage / entry.filename).open("xb") as f:
                        f.write(payload)
            added = list(stage.iterdir())
            for src in added:
                os.link(src, out / src.name)
        print(f"{out}: {len(known) + len(added)} training NPZs, {len(added)} downloaded")
    finally:
        os.close(directory_fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", help="Server run name, e.g. random_logit040_090.X2kjUJOs")
    parser.add_argument("out", type=Path, help="Local training directory")
    parser.add_argument("--committed", action="store_true",
                        help="Sync the contiguous prefix of completed scenes from an active batch")
    args = parser.parse_args()
    fetch(args.job, args.out, committed=args.committed)
