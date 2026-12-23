import unittest
from build37 import *

class Build(unittest.TestCase):
    def test_clock(self):
        assets=sources()
        for name,body in assets.items():compile(body,name,"exec")
        text=assets["gpu37.py"]
        self.assertIn('package["pc_owner"]+".clock37.json"',text)
        self.assertEqual(text.count(str(LIMIT)),2)
        self.assertNotIn('gpu36.py',text)

    def test_shell_unchanged(self):
        self.assertEqual(sources()["shell37.py"],(V/"out/review36/shell36.py").read_text())

    def test_manifests(self):
        if (D/"prepared.json").exists():
            verify()
        for t in TASKS:
            k=key(*t)
            if (D/"prepared.json").exists():
                pkg=rd(GPU/k/"manifest.json")
            else:
                pkg=manifest(t,{},"dry","only")
            self.assertEqual(set(pkg["examples"]),{t[1]})
            self.assertEqual(pkg["pc_owner"],k)
            spec=pkg["jobs"][k]
            self.assertEqual((spec["rate"],spec["batch"],spec["updates"]),(RATES[t[0]],1,8000))
            self.assertEqual(pkg["experiment"]["rule"],PIN)
