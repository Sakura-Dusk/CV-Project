#!/usr/bin/env python3
"""Upload files through an interactive SSH TTY with end-to-end SHA-256 checks.

This is a fallback for jump hosts that permit an interactive shell but block
SFTP, legacy SCP, rsync, and SSH port forwarding. File bytes are base64 encoded
locally, streamed through one persistent TTY, decoded to ``<name>.part`` on the
remote host, verified, and atomically renamed.
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import os
import pty
import select
import shlex
import struct
import sys
import termios
import time
from pathlib import Path, PurePosixPath


CURSOR_QUERY = b"\x1b[6n"
CURSOR_REPLY = b"\x1b[1;1R"
RAW_CHUNK_SIZE = 12 * 1024 * 1024  # Divisible by 3: no padding between chunks.


class SSHPTY:
    def __init__(self, ssh_config: Path, host: str) -> None:
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.execvp(
                "ssh",
                [
                    "ssh",
                    "-F",
                    str(ssh_config),
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "StrictHostKeyChecking=accept-new",
                    "-o",
                    "ConnectTimeout=15",
                    "-tt",
                    host,
                ],
            )
        fcntl.ioctl(
            self.fd,
            termios.TIOCSWINSZ,
            struct.pack("HHHH", 40, 160, 0, 0),
        )
        self.buffer = b""

    def _read(self, timeout: float) -> bytes:
        readable, _, _ = select.select([self.fd], [], [], max(0.0, timeout))
        if not readable:
            return b""
        try:
            data = os.read(self.fd, 65536)
        except OSError as exc:
            raise RuntimeError("SSH connection closed") from exc
        if not data:
            raise RuntimeError("SSH connection closed")
        if CURSOR_QUERY in data:
            os.write(self.fd, CURSOR_REPLY)
            data = data.replace(CURSOR_QUERY, b"")
        self.buffer = (self.buffer + data)[-131072:]
        return data

    def wait_for(self, markers: bytes | list[bytes], timeout: float) -> bytes:
        if isinstance(markers, bytes):
            markers = [markers]
        deadline = time.monotonic() + timeout
        while True:
            for marker in markers:
                if marker in self.buffer:
                    self.buffer = self.buffer.split(marker, 1)[1]
                    return marker
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                tail = self.buffer[-2000:].decode("utf-8", "replace")
                raise TimeoutError(
                    f"Timed out waiting for {markers!r}; SSH output tail: {tail}"
                )
            self._read(min(1.0, remaining))

    def write_all(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            try:
                written = os.write(self.fd, view)
            except OSError as exc:
                raise RuntimeError("SSH connection closed while writing") from exc
            view = view[written:]

    def command(self, command: str) -> None:
        self.write_all(command.encode("utf-8") + b"\n")

    def close(self) -> None:
        try:
            self.command("stty echo 2>/dev/null; exit")
        except (OSError, RuntimeError):
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass
        try:
            os.waitpid(self.pid, 0)
        except ChildProcessError:
            pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_relative(local_root: Path, value: str) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = local_root / candidate
    resolved = candidate.resolve(strict=True)
    try:
        relative = resolved.relative_to(local_root)
    except ValueError as exc:
        raise ValueError(f"Path is outside --local-root: {value}") from exc
    if "\n" in relative.as_posix() or "\r" in relative.as_posix():
        raise ValueError(f"Newlines are not allowed in paths: {value!r}")
    return relative


def collect_files(local_root: Path, paths: list[str], list_files: list[Path]) -> list[Path]:
    requested = list(paths)
    for list_path in list_files:
        with list_path.open(encoding="utf-8") as source:
            requested.extend(
                line.strip()
                for line in source
                if line.strip() and not line.lstrip().startswith("#")
            )
    if not requested:
        raise ValueError("No input paths were supplied")

    files: dict[str, Path] = {}
    for value in requested:
        relative = normalize_relative(local_root, value)
        local_path = local_root / relative
        if local_path.is_dir():
            descendants = sorted(path for path in local_path.rglob("*") if path.is_file())
            for descendant in descendants:
                child = descendant.resolve(strict=True).relative_to(local_root)
                files[child.as_posix()] = child
        elif local_path.is_file():
            files[relative.as_posix()] = relative
        else:
            raise ValueError(f"Not a regular file or directory: {value}")
    return list(files.values())


def upload_file(
    session: SSHPTY,
    local_root: Path,
    remote_root: PurePosixPath,
    relative: Path,
) -> None:
    local_path = local_root / relative
    relative_posix = PurePosixPath(relative.as_posix())
    remote_path = remote_root / relative_posix
    remote_part = PurePosixPath(f"{remote_path}.part")
    remote_parent = remote_path.parent

    size = local_path.stat().st_size
    encoded_size = 4 * ((size + 2) // 3)
    digest = sha256_file(local_path)
    token = f"{digest[:16]}_{size}"
    ready = f"__SSH_STREAM_READY_{token}__".encode()
    skipped = f"__SSH_STREAM_SKIP_{token}__".encode()
    done = f"__SSH_STREAM_DONE_{token}__".encode()
    failed = f"__SSH_STREAM_FAIL_{token}__".encode()

    q_path = shlex.quote(str(remote_path))
    q_part = shlex.quote(str(remote_part))
    q_parent = shlex.quote(str(remote_parent))
    command = (
        f"mkdir -p {q_parent}; "
        f"if [ -f {q_path} ] && "
        f"[ \"$(sha256sum {q_path} | cut -d' ' -f1)\" = {digest} ]; then "
        f"printf '{skipped.decode()}\\n'; "
        f"else printf '{ready.decode()}\\n'; stty -icanon min 1 time 0; "
        f"head -c {encoded_size} | base64 -d > {q_part}; rc=$?; stty icanon; "
        f"actual=$(sha256sum {q_part} 2>/dev/null | cut -d' ' -f1); "
        f"if [ \"$rc\" -eq 0 ] && [ \"$actual\" = {digest} ]; then "
        f"mv -f {q_part} {q_path}; printf '{done.decode()}\\n'; "
        f"else printf '{failed.decode()} rc=%s sha256=%s\\n' \"$rc\" \"$actual\"; fi; fi"
    )
    session.command(command)
    first = session.wait_for([skipped, ready], timeout=300)
    if first == skipped:
        print(f"SKIP {relative.as_posix()} (already verified)", flush=True)
        return

    sent = 0
    with local_path.open("rb") as source:
        while True:
            raw = source.read(RAW_CHUNK_SIZE)
            if not raw:
                break
            session.write_all(base64.b64encode(raw))
            sent += len(raw)
            print(
                f"SEND {relative.as_posix()}: "
                f"{sent / 1048576:.1f}/{size / 1048576:.1f} MiB",
                flush=True,
            )

    result = session.wait_for([done, failed], timeout=max(300, size / 1048576 * 10))
    if result == failed:
        tail = session.buffer[-1000:].decode("utf-8", "replace")
        raise RuntimeError(f"Remote checksum mismatch for {relative}: {tail}")
    print(f"OK   {relative.as_posix()} sha256={digest}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-config", required=True, type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--local-root", required=True, type=Path)
    parser.add_argument("--remote-root", required=True)
    parser.add_argument(
        "--files-from",
        action="append",
        default=[],
        type=Path,
        help="Read relative paths from this UTF-8 file; may be repeated",
    )
    parser.add_argument("paths", nargs="*")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    local_root = args.local_root.resolve(strict=True)
    if not local_root.is_dir():
        raise SystemExit(f"--local-root is not a directory: {local_root}")
    remote_root = PurePosixPath(args.remote_root)
    if not remote_root.is_absolute() or ".." in remote_root.parts:
        raise SystemExit("--remote-root must be an absolute normalized POSIX path")
    try:
        files = collect_files(local_root, args.paths, args.files_from)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(f"FILES {len(files)}", flush=True)
    session = SSHPTY(args.ssh_config, args.host)
    try:
        session.wait_for(b"$ ", 60)
        session.command("stty -echo")
        session.wait_for(b"$ ", 15)
        prerequisites_ok = b"__SSH_STREAM_PREREQUISITES_OK__"
        prerequisites_fail = b"__SSH_STREAM_PREREQUISITES_FAIL__"
        session.command(
            "if command -v base64 >/dev/null && command -v sha256sum >/dev/null "
            "&& command -v head >/dev/null && command -v stty >/dev/null; then "
            "printf '__SSH_STREAM_PREREQUISITES_OK__\\n'; else "
            "printf '__SSH_STREAM_PREREQUISITES_FAIL__\\n'; fi"
        )
        status = session.wait_for([prerequisites_ok, prerequisites_fail], 30)
        if status == prerequisites_fail:
            raise RuntimeError("Remote host lacks base64, sha256sum, head, or stty")
        for relative in files:
            upload_file(session, local_root, remote_root, relative)
    finally:
        session.close()
    print("ALL FILES VERIFIED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
