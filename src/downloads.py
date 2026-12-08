"""CIFAR-100 downloads with an explicit CA bundle and archive integrity checks."""
from pathlib import Path
import re
import ssl
from urllib.error import URLError
from urllib.request import Request, urlopen

import certifi
from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import check_integrity, extract_archive

_RANGE_BYTES = 8 * 1024 * 1024


def download_archive(url, path, md5):
    """Stream an HTTPS archive to a temporary file, verify, then publish atomically.

    Use certifi's CA bundle for this connection only. Windows' default certificate
    store may select an expired certificate chain for the upstream CIFAR host.
    Certificate and hostname verification remain enabled.
    """
    path = Path(path)
    if check_integrity(path, md5):
        return path
    if not url.startswith("https://"):
        raise ValueError("Dataset downloads require HTTPS")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    if check_integrity(partial, md5):
        partial.replace(path)
        return path
    context = ssl.create_default_context(cafile=certifi.where())
    resume_bytes = partial.stat().st_size if partial.exists() else 0
    print(f"Downloading {path.name} over verified HTTPS...", flush=True)
    if resume_bytes:
        print(f"Resuming from {resume_bytes / 2**20:.1f} MiB; final checksum is still required.", flush=True)
    try:
        written = resume_bytes
        next_progress = (written // (8 * 1024 * 1024) + 1) * 8 * 1024 * 1024
        with partial.open("ab" if resume_bytes else "wb") as target:
            while True:
                # The host can stall on a single large response. Bounded byte ranges
                # avoid that path; servers without range support can still return 200.
                request = Request(url, headers={"User-Agent": "neural-network-compression",
                                  "Range": f"bytes={written}-{written + _RANGE_BYTES - 1}"})
                with urlopen(request, context=context, timeout=60) as response:
                    if not response.geturl().startswith("https://"):
                        raise RuntimeError("Dataset host redirected to a non-HTTPS URL")
                    ranged = response.status == 206
                    if ranged:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                        if match is None:
                            raise RuntimeError("Dataset host returned an invalid Content-Range")
                        start, end, total = map(int, match.groups())
                        if start != written or not start <= end < total:
                            raise RuntimeError("Dataset host returned an unexpected byte range")
                    else:
                        if written:
                            raise RuntimeError("Dataset host stopped supporting byte ranges during download")
                        total = int(response.headers.get("Content-Length", 0))
                    before = written
                    while True:
                        chunk = response.read(64 * 1024)
                        if not chunk:
                            break
                        target.write(chunk)
                        written += len(chunk)
                        if written >= next_progress:
                            progress = f" ({100 * written / total:.0f}%)" if total else ""
                            print(f"  {written / 2**20:.0f} MiB{progress}", flush=True)
                            next_progress += 8 * 1024 * 1024
                if not ranged:
                    break
                if written - before != end - start + 1:
                    raise RuntimeError("Dataset host returned an incomplete byte range; retry data preparation")
                if written == total:
                    break
        if not check_integrity(partial, md5):
            raise RuntimeError("CIFAR-100 archive checksum failed; run data preparation again to retry")
        partial.replace(path)
    except (URLError, ssl.SSLError, OSError) as error:
        raise RuntimeError(f"CIFAR-100 download failed with verified HTTPS: {error}. "
                           "Check your internet connection and system clock, then retry. "
                           "Any partial download is retained for resuming.") from error
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    print("Download complete; archive checksum verified.", flush=True)
    return path


class VerifiedCIFAR100(CIFAR100):
    """Keep torchvision's data/label format and checksums, using scoped TLS trust."""
    def download(self):
        if self._check_integrity():
            return
        archive = download_archive(self.url, Path(self.root) / self.filename, self.tgz_md5)
        print("Extracting CIFAR-100...", flush=True)
        extract_archive(str(archive), self.root)
        if not self._check_integrity():
            raise RuntimeError("Extracted CIFAR-100 files failed torchvision integrity checks")
