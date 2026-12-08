"""Downloads must keep TLS verification and reject incomplete/corrupt archives."""
import hashlib
import io
import ssl
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from src import downloads


class Response(io.BytesIO):
    def __init__(self, value, content_range=None):
        super().__init__(value)
        self.headers = {"Content-Length": str(len(value))}
        self.status = 206 if content_range else 200
        if content_range:
            self.headers["Content-Range"] = content_range

    def geturl(self):
        return "https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz"


class DownloadChecks(unittest.TestCase):
    def test_scoped_verified_context_checksum_and_cache(self):
        payload = b"download fixture"
        digest = hashlib.md5(payload).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "archive.tar.gz"
            original_context = ssl._create_default_https_context
            with patch.object(downloads, "urlopen", return_value=Response(payload)) as open_url:
                downloads.download_archive("https://example.org/archive", path, digest)
                context = open_url.call_args.kwargs["context"]
                self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
                self.assertTrue(context.check_hostname)
                downloads.download_archive("https://example.org/archive", path, digest)
                self.assertEqual(open_url.call_count, 1)
            self.assertEqual(path.read_bytes(), payload)
            self.assertIs(ssl._create_default_https_context, original_context)

    def test_corrupt_archive_never_promoted(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "archive.tar.gz"
            with patch.object(downloads, "urlopen", return_value=Response(b"corrupt")):
                with self.assertRaisesRegex(RuntimeError, "checksum failed"):
                    downloads.download_archive("https://example.org/archive", path, hashlib.md5(b"correct").hexdigest())
            self.assertFalse(path.exists())
            self.assertFalse(path.with_name(path.name + ".part").exists())

    def test_range_download_assembles_and_verifies_complete_file(self):
        payload = b"abcdefghij"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "archive.tar.gz"
            responses = [Response(payload[:4], "bytes 0-3/10"), Response(payload[4:8], "bytes 4-7/10"), Response(payload[8:], "bytes 8-9/10")]
            with patch.object(downloads, "_RANGE_BYTES", 4), patch.object(downloads, "urlopen", side_effect=responses) as open_url:
                downloads.download_archive("https://example.org/archive", path, hashlib.md5(payload).hexdigest())
                ranges = [call.args[0].get_header("Range") for call in open_url.call_args_list]
                self.assertEqual(ranges, ["bytes=0-3", "bytes=4-7", "bytes=8-11"])
            self.assertEqual(path.read_bytes(), payload)

    def test_certificate_error_stays_verified_and_actionable(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "archive.tar.gz"
            failure = URLError(ssl.SSLCertVerificationError("certificate has expired"))
            with patch.object(downloads, "urlopen", side_effect=failure) as open_url:
                with self.assertRaisesRegex(RuntimeError, "verified HTTPS"):
                    downloads.download_archive("https://example.org/archive", path, "0" * 32)
                self.assertEqual(open_url.call_count, 1)
            self.assertFalse(path.exists())

    def test_partial_download_resumes_and_verifies_whole_archive(self):
        payload = b"abcdefghij"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "archive.tar.gz"
            path.with_name(path.name + ".part").write_bytes(payload[:4])
            with patch.object(downloads, "urlopen", return_value=Response(payload[4:], "bytes 4-9/10")) as open_url:
                downloads.download_archive("https://example.org/archive", path, hashlib.md5(payload).hexdigest())
                self.assertEqual(open_url.call_args.args[0].get_header("Range"), f"bytes=4-{4 + downloads._RANGE_BYTES - 1}")
            self.assertEqual(path.read_bytes(), payload)

    def test_completed_partial_recovers_without_network(self):
        payload = b"complete archive fixture"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "archive.tar.gz"
            partial = path.with_name(path.name + ".part")
            partial.write_bytes(payload)
            with patch.object(downloads, "urlopen") as open_url:
                downloads.download_archive("https://example.org/archive", path, hashlib.md5(payload).hexdigest())
                open_url.assert_not_called()
            self.assertEqual(path.read_bytes(), payload)
            self.assertFalse(partial.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
