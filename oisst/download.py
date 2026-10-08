"""Resumable HTTPS download of yearly OISST files."""
import os
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
from tqdm import tqdm

CHUNK = 1 << 20  # 1 MiB


def remote_info(url, session):
    r = session.head(url, timeout=60, allow_redirects=True)
    r.raise_for_status()
    size = int(r.headers["Content-Length"])
    modified = parsedate_to_datetime(r.headers["Last-Modified"]).timestamp()
    return size, modified


def is_current(dest: Path, size, modified):
    """Local file is complete and at least as new as the remote copy."""
    return dest.exists() and dest.stat().st_size == size and dest.stat().st_mtime >= modified - 1


def download_file(url, dest: Path, retries=5, position=0):
    """Download url to dest, resuming a partial .part file. Returns dest."""
    session = requests.Session()
    size, modified = remote_info(url, session)
    if is_current(dest, size, modified):
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > size:  # remote file shrank/changed; start over
            part.unlink()
            have = 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=120) as r:
                if have and r.status_code != 206:  # server ignored Range
                    have = 0
                r.raise_for_status()
                with open(part, "ab" if have else "wb") as f, tqdm(
                    total=size, initial=have, unit="B", unit_scale=True,
                    desc=dest.name, position=position, leave=False,
                ) as bar:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        bar.update(len(chunk))
            if part.stat().st_size != size:
                raise IOError(f"incomplete: {part.stat().st_size} of {size} bytes")
            part.replace(dest)
            # Stamp with the server's mtime so is_current() can detect updates.
            os.utime(dest, (modified, modified))
            return dest
        except (requests.RequestException, IOError) as e:
            if attempt == retries:
                raise
            wait = 2 ** attempt
            tqdm.write(f"{dest.name}: {e} — retry {attempt}/{retries} in {wait}s")
            time.sleep(wait)
