"""Reproducible queue/regulation tests. No network, hardware or user code."""

import tempfile
import threading
import time
import unittest

from desk import Desk, Problem, points, quota, sample


class Queue(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d = Desk(self.temp.name)
        self.addCleanup(self.d.db.close)

    def admin(self, op, i=None, **args):
        return self.d.action("admin", dict(op=op, rev=self.d.s["rev"], id=i, **args))

    def test_isolation(self):
        p = self.d.view("Полюс")
        self.assertTrue(all(x["team"] == "Полюс" for x in p["projects"]))
        self.assertFalse(p["audit"])
        for op in (
            "pick",
            "up",
            "release",
            "score",
            "team",
            "pause",
            "cancel",
            "start",
            "stop",
        ):
            with self.assertRaises(Problem):
                self.d.action("Полюс", dict(op=op, id=4))
        with self.assertRaises(Problem):
            self.d.action("Полюс", dict(op="join", mode="practice", pid=2))

    def test_project(self):
        for blob in (b"junk", sample("Квант", "tree"), sample("Полюс", "snowmen")):
            with self.assertRaises(Problem):
                self.d.action("Полюс", dict(op="add", task="tree"), blob)
        ids = [
            self.d.action(
                "Полюс", dict(op="add", task="tree"), sample("Полюс", "tree")
            )["project"]
            for _ in range(2)
        ]
        self.assertEqual(ids[0], ids[1])

    def test_order(self):
        self.admin("first", 8)
        self.assertEqual(self.d.s["queue"][0], 8)
        self.admin("last", 8)
        self.admin("down", 4)
        self.admin("hold", 5)
        self.admin("restore", 5)
        self.admin("sort")
        self.assertEqual(self.d.s["queue"], [7, 5, 6, 4, 8])
        self.admin("pause")
        with self.assertRaises(Problem):
            self.admin("pick", 7)
        self.admin("pause")
        self.admin("pick", 8)
        with self.assertRaises(Problem):
            self.admin("pick", 7)
        self.admin("release", 8)
        self.assertEqual(self.d.s["queue"][0], 8)

    def test_concurrent(self):
        rev = self.d.s["rev"]

        def try_pick(i):
            try:
                self.d.action("admin", dict(op="pick", id=i, rev=rev))
            except Problem:
                pass

        threads = [threading.Thread(target=try_pick, args=(i,)) for i in [4, 5, 6]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sum(r["status"] == "ready" for r in self.d.s["runs"]), 1)

    def test_score(self):
        self.assertEqual(points("tree", dict(count=6, extra=True)), 0)
        self.assertEqual(points("ornaments", dict(count=5, extra=True)), 8)
        self.assertEqual(points("snowmen", dict(count=3)), 3)
        with self.assertRaises(Problem):
            points("snowmen", dict(count=6))
        with self.assertRaises(Problem):
            self.admin("score", 1, count=4)
        self.admin("score", 1, count=4, note="Пересмотрено по видео")
        self.assertEqual(self.d.s["audit"][-1]["details"]["old"], 3)

    def test_quota(self):
        self.admin("settings", **dict(self.d.s["settings"], practice=1))
        self.d.action("Полюс", dict(op="join", mode="practice", pid=1))
        with self.assertRaises(Problem):
            self.d.action("Полюс", dict(op="join", mode="practice", pid=1))
        self.d.action("Полюс", dict(op="cancel", id=9))
        self.assertEqual(quota(self.d.s, "Полюс", "ornaments", "practice"), 1)
        self.admin("settings", **dict(self.d.s["settings"], phase="closed"))
        with self.assertRaises(Problem):
            self.d.action("Полюс", dict(op="join", mode="ranked", pid=1))

    def test_retry(self):
        r = self.d.s["runs"][3]
        self.admin("pick", 4)
        with self.assertRaises(Problem):
            self.admin("start", 4, clear=True, scene=True, digest="invalid")
        self.admin(
            "start", 4, clear=True, scene=True, digest=self.d.s["projects"][1]["digest"]
        )
        self.admin("stop", 4)
        for _ in range(100):
            if not self.d.signals:
                break
            time.sleep(0.01)
        self.admin("retry", 4, note="Сбой стенда")
        first = self.d.s["queue"][0]
        self.assertEqual(self.d.s["runs"][first - 1]["pid"], r["pid"])
        self.assertEqual(quota(self.d.s, "Квант", "snowmen", "ranked"), 1)

    def test_persistence(self):
        self.admin("pick", 6)
        self.admin("pause")
        d = Desk(self.temp.name)
        self.addCleanup(d.db.close)
        self.assertTrue(d.s["paused"])
        self.assertEqual(d.s["queue"][0], 6)
        self.assertFalse(d.signals)

    def test_unpublished(self):
        self.admin("settings", **dict(self.d.s["settings"], publish=False))
        self.assertFalse(self.d.view("Полюс")["board"])
        self.assertTrue(self.d.view("admin")["board"])
        self.assertNotIn(2, [x["id"] for x in self.d.view("Полюс")["runs"]])


if __name__ == "__main__":
    unittest.main()
