import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from crashbench.data.unpack import main, unpack


class UnpackTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).parent))
        self.src, self.dst = Path(tmp) / "mounted", Path(tmp) / "local"
        self.src.mkdir()
        self.index = self.src / "index.csv"
        self.index.write_text("example,run_id,split\nE01_tube,r1,train\n", encoding="utf-8")

    def archive(self, name, *members):
        with tarfile.open(self.src / name, "w") as tar:
            for member in members:
                if isinstance(member, tarfile.TarInfo):
                    tar.addfile(member)
                else:
                    info = tarfile.TarInfo(member)
                    info.size = 2
                    tar.addfile(info, io.BytesIO(b"{}"))

    def test_unpack_both_extensions_and_skip_verified_archives(self):
        with self.index.open("a", encoding="utf-8") as stream:
            stream.write("E05_variant,r2,val\n")
        self.archive("E01.cbtar", "E01_tube/r1.zarr/.verified", "E01_tube/r1.zarr/.zgroup")
        self.archive("E05.tar", "E05_variant/r2.zarr/zarr.json", "E05_variant/r2.zarr/.verified")
        main(["unpack", str(self.src), str(self.dst)])
        self.assertEqual((self.dst / "index.csv").read_bytes(), self.index.read_bytes())
        self.assertEqual((self.dst / "E01_tube/r1.zarr/.zgroup").read_bytes(), b"{}")
        self.assertTrue((self.dst / "E05_variant/r2.zarr/.verified").is_file())
        with patch("tarfile.open", side_effect=AssertionError("reopened archive")):
            self.assertEqual(unpack(self.src, self.dst), (0, 2))

    def test_restart_after_missing_archive_and_marker(self):
        with self.index.open("a", encoding="utf-8") as stream:
            stream.write("E05_variant,r2,val\n")
        self.archive("E01.tar", "E01_tube/r1.zarr/.verified", "E01_tube/r1.zarr/.zgroup")
        with self.assertRaisesRegex(ValueError, "missing from archives"):
            unpack(self.src, self.dst)
        self.assertFalse((self.dst / "index.csv").exists())
        self.archive("E05.tar", "E05_variant/r2.zarr/zarr.json")
        with self.assertRaisesRegex(ValueError, "missing .verified"):
            unpack(self.src, self.dst)
        self.assertFalse((self.dst / "E05_variant/r2.zarr").exists())
        self.archive("E05.tar", "E05_variant/r2.zarr/zarr.json", "E05_variant/r2.zarr/.verified")
        self.assertEqual(unpack(self.src, self.dst), (1, 1))

    def test_reject_traversal_and_link_even_after_marker(self):
        link = tarfile.TarInfo("E01_tube/r1.zarr/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../escape"
        for member in ("../escape", "/escape", "E01_tube/r1.zarr/../../escape", link):
            with self.subTest(member=member):
                self.archive("E01.tar", "E01_tube/r1.zarr/.verified", member)
                with self.assertRaises(ValueError):
                    unpack(self.src, self.dst)
                self.assertEqual(list(self.dst.iterdir()), [])

    def test_preserve_unverified_destination(self):
        existing = self.dst / "E01_tube/r1.zarr/.zgroup"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"existing data")
        self.archive("E01.tar", "E01_tube/r1.zarr/.verified", "E01_tube/r1.zarr/.zgroup")
        with self.assertRaisesRegex(FileExistsError, "missing .verified"):
            unpack(self.src, self.dst)
        self.assertEqual(existing.read_bytes(), b"existing data")
