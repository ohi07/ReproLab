import hashlib
import os
import random
import tempfile
from pathlib import Path
from unittest import TestCase, mock, skipUnless
from uuid import uuid4

from fastapi.testclient import TestClient

from reprolab.api import create_app
from reprolab.client import Tracker, fingerprint, gpu_sample
from reprolab.demo import DEMO
from reprolab.reports import escape


class Tests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patch = mock.patch.dict(os.environ, REPROLAB_HOME=tmp.name)
        patch.start()
        self.addCleanup(patch.stop)
        self.http = TestClient(create_app(), base_url="http://testserver/api/")
        self.addCleanup(self.http.close)
        self.lab = Tracker()
        self.lab.http.close()
        self.lab.http = self.http
        self.project = uuid4().hex
        self.data = self.root / "input"
        self.data.write_text("foo")

    def plan(self, seed=42, name="test", epochs=2):
        return self.lab.plan(self.project, name, seed, epochs)

    def test_content_hash(self):
        folder = self.root / "folder"
        folder.mkdir()
        (folder / "input").write_text("foo")
        self.assertEqual(fingerprint(folder), fingerprint(self.data))
        self.data.write_text("bar")
        self.assertNotEqual(fingerprint(folder), fingerprint(self.data))
        (folder / "input").rename(folder / "copy")
        self.data.write_text("foo")
        self.assertNotEqual(fingerprint(folder), fingerprint(self.data))

    def test_paired_difference(self):
        for name, seed, value in [
            ("Baseline", 1, 0.6),
            ("Baseline", 2, 0.4),
            ("A1", 1, 0.7),
            ("A1", 3, 0.3),
        ]:
            with self.lab.train(self.plan(seed, name), self.data, {}) as run:
                run.log(2, accuracy=value)
        groups = self.http.get("dashboard", params={"project": self.project}).json()[
            "summary"
        ]
        paired = next(r for r in groups if r["name"] == "A1")["paired"]["accuracy"]
        self.assertEqual(paired["seeds"], [1])
        self.assertAlmostEqual(paired["delta"], 0.1)
        with self.assertRaises(RuntimeError):
            self.plan(4, "A1", 3)

    def test_stats(self):
        for i, x in enumerate((0.5, 0.6, 0.7)):
            with self.lab.train(self.plan(i), self.data, {}) as run:
                run.log(1, loss=0.1)
                run.log(2, accuracy=x, f1=0.8 if i == 1 else None)
        with self.lab.train(self.plan(3), self.data, {}) as run:
            run.log(1, accuracy=0.99)
        r = self.http.get("dashboard", params=dict(project=self.project)).json()[
            "summary"
        ][0]
        self.assertAlmostEqual(r["accuracy"]["mean"], 0.6)
        self.assertAlmostEqual(r["accuracy"]["sd"], 0.1)
        self.assertEqual(r["seeds"], [0, 1, 2])
        self.assertEqual(r["f1"], dict(mean=0.8, sd=None, n=1))
        self.assertEqual(r["loss"]["n"], 0)

    def test_duplicate_and_lifecycle(self):
        rid = self.plan()
        with self.assertRaises(RuntimeError):
            self.plan()
        with self.lab.train(rid, self.data, {}) as r:
            r.log(1, loss=0.2)
            for kw in (
                dict(epoch=1, loss=0.1),
                dict(epoch=3, f1=1),
                dict(epoch=2, accuracy=1.5),
                dict(epoch=2),
            ):
                with self.assertRaises(RuntimeError):
                    r.log(**kw)
            with self.assertRaises(RuntimeError):
                r.finish("completed")
        self.assertEqual(self.lab.info(rid)["status"], "paused")
        with self.lab.train(rid, self.data, {}, resume=True) as resumed:
            self.assertEqual(resumed.epoch, 0)
            resumed.log(2, f1=0.9)
        info = self.lab.info(rid)
        self.assertEqual(info["status"], "completed")
        self.assertEqual(info["sessions"][-1]["discarded"], 1)
        self.assertNotIn("writer", info)
        with self.assertRaises(RuntimeError):
            with self.lab.train(rid, self.data, {}, resume=True):
                pass

    def test_cohort(self):
        rid = self.plan()
        with self.lab.train(rid, self.data, {"lr": 0.1}):
            pass
        with self.assertRaises(RuntimeError):
            with self.lab.train(self.plan(43), self.data, {"lr": 0.2}):
                pass
        self.data.write_text("change")
        with self.assertRaises(ValueError):
            with self.lab.train(rid, self.data, {"lr": 0.1}, resume=True):
                pass
        with self.assertRaises(RuntimeError):
            with self.lab.train(self.plan(43, "different"), self.data, {}):
                pass

    def test_recover(self):
        rid = self.plan()
        with self.lab.train(rid, self.data, {}) as old:
            old.log(1, f1=0.1)
            with self.lab.train(rid, self.data, {}, resume=True, recover=True) as new:
                with self.assertRaises(RuntimeError):
                    old.log(2, f1=0.2)
                new.log(1, f1=0.2)
                old.closed = True

    def test_failed_and_checksum(self):
        rid = self.plan()
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            with self.lab.train(rid, self.data, {}) as r:
                r.log(1, f1=0.2)
                self.lab.request(
                    "PUT",
                    r.path + "checkpoints/1",
                    headers=r.headers,
                    params={"sha256": hashlib.sha256(b"other").hexdigest()},
                    content=b"file",
                )
        self.assertEqual(self.lab.info(rid)["status"], "failed")
        self.assertEqual(self.lab.info(rid)["checkpoints"], [])

    def test_exports(self):
        for fmt, marker in (
            ("csv", b"True,"),
            ("tex", b"Synthetic example"),
            ("pdf", b"%PDF"),
            ("svg", b"<svg"),
            ("png", b"PNG"),
        ):
            r = self.http.get("export/" + fmt, params=dict(project=DEMO, seed=42))
            self.assertEqual(r.status_code, 200)
            self.assertIn(marker, r.content)
        self.assertEqual(escape("A_1&%"), r"A\_1\&\%")

    def test_origin_and_demo(self):
        self.assertEqual(
            self.http.get(
                "dashboard", headers={"origin": "http://outside.example"}
            ).status_code,
            403,
        )
        with self.assertRaises(RuntimeError):
            self.lab.plan(DEMO, "test", 1, 10)
        self.assertTrue(
            self.http.get("dashboard", params=dict(project=DEMO)).json()["demo"]
        )

    def test_gpu(self):
        with mock.patch(
            "reprolab.client.command",
            return_value="RTX 4090, 90, 1234, 24564\nBad, N/A, 1, 2",
        ):
            self.assertEqual(
                gpu_sample(),
                [dict(name="RTX 4090", utilization=90, memory_mb=1234, total_mb=24564)],
            )

    @skipUnless(os.getenv("TEST_TORCH"), "set TEST_TORCH=1 for training")
    def test_exact_resume(self):
        import numpy as np
        import torch

        def train(rid, resume=False, stop=4):
            with self.lab.train(rid, self.data, {}, resume=resume) as run:
                model = torch.nn.Linear(3, 1)
                opt = torch.optim.Adam(model.parameters())
                extra = run.restore(model, opt)
                if resume:
                    self.assertEqual(extra["example"], 123)
                for epoch in range(run.epoch + 1, stop + 1):
                    opt.zero_grad()
                    loss = (
                        model(torch.rand(5, 3) * random.random() + np.random.rand())
                        .square()
                        .mean()
                    )
                    loss.backward()
                    opt.step()
                    run.log(epoch, loss=loss.item())
                    if epoch == 2:
                        run.save(model, opt, example=123)
                return model.weight.detach().clone()

        full = train(self.plan(name="full", epochs=4))
        rid = self.plan(epochs=4)
        train(rid, stop=3)
        continued = train(rid, resume=True)
        self.assertTrue(torch.equal(full, continued))
        self.assertEqual(self.lab.info(rid)["sessions"][-1]["discarded"], 1)
