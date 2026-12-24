"""Reproducible queue/regulation tests. No network, hardware or user code."""

import io
import json
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import zipfile
from pathlib import Path

from service.desk.server import default_data
from service.desk.state import (
    SPEC,
    TASKS,
    WINTER,
    Desk,
    Problem,
    kit,
    points,
    quota,
    sample,
)
from service.projects import CAMS, pack


class Queue(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d = Desk(self.temp.name)
        self.addCleanup(self.d.db.close)

    def admin(self, op, i=None, **args):
        return self.d.action("admin", dict(op=op, rev=self.d.s["rev"], id=i, **args))

    def test_public_kit(self):
        self.assertEqual(set(SPEC["tasks"]), set(TASKS))
        with zipfile.ZipFile(io.BytesIO(kit())) as z:
            self.assertIn("service/projects.py", z.namelist())
            self.assertIn("sdk/spec.json", z.namelist())
            for name in z.namelist():
                self.assertEqual(z.read(name), (WINTER / name).read_bytes())
            z.extractall(self.temp.name)
        for task in TASKS:
            path = Path(self.temp.name) / f"{task}.zip"
            pack(
                Path(self.temp.name) / "examples/gym",
                path,
                task,
                "Team",
                "agent.py:run",
                "gym",
                CAMS,
            )
            self.assertEqual(path.read_bytes(), sample("Team", task))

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
        self.d.s["runs"][3]["error"] = "Stale frame shoulder_down"
        self.admin("retry", 4)
        self.assertEqual(self.d.s["runs"][3]["note"], "Stale frame shoulder_down")
        self.assertEqual(self.d.s["audit"][-1]["details"], "Stale frame shoulder_down")
        first = self.d.s["queue"][0]
        self.assertEqual(self.d.s["runs"][first - 1]["pid"], r["pid"])
        self.assertEqual(quota(self.d.s, "Квант", "snowmen", "ranked"), 1)

    def test_void_without_reason(self):
        self.admin("pick", 4)
        self.d.s["runs"][3].update(status="review")
        self.admin("void", 4)
        row = self.d.s["runs"][3]
        self.assertEqual((row["status"], row["note"]), ("void", "Технический сбой"))
        self.assertNotIn(4, self.d.s["queue"])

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


class Shared(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.d = Desk(self.base / "sim", "sim")
        self.addCleanup(self.d.db.close)
        d = self.d
        self.code = d.action("admin", dict(op="team", name="A"))["code"]
        d.action("admin", dict(op="team", name="B"))
        d.action(
            "admin",
            dict(
                op="settings",
                rev=d.s["rev"],
                **dict(d.s["settings"], phase="practice", practice=1),
            ),
        )
        d.action("A", dict(op="add", task="tree"), sample("A", "tree"))
        self.p = d.s["projects"][0]
        self.origin = d.new(d.s, self.p, "sim")
        self.origin.update(status="done", score=0)
        d.commit(d.s, "system", "finish", 1)
        self.req = dict(
            op="join", mode="practice", pid=1, digest=self.p["digest"], sourceSim=1
        )
        (d.root / "1").mkdir()
        (d.root / "1/summary.json").write_text(
            json.dumps(
                dict(backend="isaac", task="tree", team="A", sha256=self.p["digest"])
            )
        )

    def test_move_and_return(self):
        d = self.d
        team_hash = d.s["teams"]["A"]
        d.db.execute("update event set mode='sim'")
        d.db.commit()
        d.db.close()
        root = default_data(self.base, "stand")
        self.assertEqual(root, self.base / "shared")
        d = Desk(root, "stand")
        self.assertEqual(d.s["teams"]["A"], team_hash)
        i = d.action("A", self.req)["id"]
        self.assertFalse(d.signals)
        d.db.close()
        d = Desk(default_data(self.base, "sim"), "sim")
        self.addCleanup(d.db.close)
        self.assertEqual(d.s["queue"], [i])
        self.assertEqual(d.s["runs"][-1]["sourceSim"], 1)
        self.assertEqual(d.s["projects"], [self.p])
        with self.assertRaises(Problem):
            Desk(root, "demo")
        with self.assertRaises(Problem):
            d.action("admin", dict(op="pick", id=i, rev=d.s["rev"]))

    def test_identity_and_quota(self):
        d = self.d
        for actor, change in [
            ("B", {}),
            ("admin", {"sourceSim": None}),
            ("admin", {"mode": "sim"}),
            ("A", {"mode": "ranked"}),
            ("admin", {"digest": "wrong"}),
        ]:
            with self.assertRaises(Problem):
                d.action(actor, dict(self.req, **change))
        self.origin.update(status="failed")
        with self.assertRaises(Problem):
            d.action("admin", self.req)
        self.origin.update(status="done")
        d.action("A", dict(op="add", task="ornaments"), sample("A", "ornaments"))
        with self.assertRaises(Problem):
            d.action(
                "admin", dict(self.req, pid=2, digest=d.s["projects"][1]["digest"])
            )
        i = d.action("admin", self.req)["id"]
        self.assertEqual(d.s["runs"][-1]["team"], "A")
        self.assertEqual(d.s["runs"][-1]["requestedBy"], "admin")
        self.assertEqual(d.view("A")["left"]["tree"]["practice"], 0)
        self.assertNotIn("sourceSim", d.view("B")["runs"][-1])
        with self.assertRaises(Problem):
            d.action("A", self.req)
        d.action("A", dict(op="cancel", id=i))
        self.assertEqual(d.view("A")["left"]["tree"]["practice"], 1)

    def test_tampering(self):
        d = self.d
        (d.root / (self.p["digest"] + ".zip")).write_bytes(b"other")
        with self.assertRaises(Problem):
            d.action("A", self.req)
        self.assertFalse(d.s["queue"])

    def test_conflicting_roots_untouched(self):
        other = Desk(self.base / "stand", "stand")
        other.db.close()
        with self.assertRaises(Problem):
            default_data(self.base, "stand")
        self.assertFalse((self.base / "shared").exists())


class StandSwitch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        d = self.d = Desk(temp.name, "stand")
        self.addCleanup(d.db.close)
        self.addCleanup(d.shutdown)
        self.devices = d.devices = Mock()
        self.devices.info.return_value = {"ready": True}
        self.devices.pictures.links.return_value = {}
        self.admin("team", name="A")
        self.admin("settings", **dict(d.s["settings"], phase="both", practice=2))
        d.action("A", dict(op="add", task="tree"), sample("A", "tree"))
        d.action("A", dict(op="join", mode="practice", pid=1))

    def admin(self, op, **kw):
        return self.d.action("admin", dict(op=op, rev=self.d.s["rev"], **kw))

    def settle(self):
        with self.d.stand_idle:
            self.assertTrue(self.d.stand_idle.wait_for(lambda: not self.d.switching, 3))

    def test_access_ready_queue_and_persistence(self):
        d = self.d
        self.assertNotIn("stand", d.view("A"))
        for op in ("connect", "disconnect"):
            with self.assertRaises(Problem):
                d.action("A", dict(op=op, rev=d.s["rev"]))
        rev = d.s["rev"]
        self.admin("pick", id=1)
        with self.assertRaises(Problem):
            d.action("admin", dict(op="disconnect", rev=rev))
        self.admin("disconnect")
        self.settle()
        self.devices.close.assert_called_once()
        self.assertEqual(d.s["queue"], [1])
        self.assertEqual(d.s["runs"][0]["status"], "queued")
        self.assertNotIn("feed", d.view("admin"))
        with self.assertRaises(Problem):
            self.admin("pause")
        with patch("service.desk.runner.Devices.open") as opened:
            other = Desk(d.root, "stand")
            other.open_stand()
            opened.assert_not_called()
            self.assertTrue(other.s["paused"])
            other.db.close()

    def test_connect_failed_then_retry_without_launch(self):
        self.admin("disconnect")
        self.settle()
        with patch("service.desk.runner.Devices.open",
                   side_effect=[OSError("busy"), self.devices]) as opened:
            self.admin("connect")
            self.settle()
            self.assertEqual(self.d.view("admin")["standError"], "busy")
            self.assertNotIn("standError", self.d.view("A"))
            self.admin("connect")
            self.settle()
            with self.assertRaises(Problem):
                self.admin("connect")
            self.assertEqual(opened.call_count, 2)
        self.assertEqual(self.d.view("admin")["stand"], "connected")
        self.assertTrue(self.d.s["paused"])
        self.devices.run.assert_not_called()

    def test_disconnect_waits_for_real_worker_and_preserves_sim(self):
        d = self.d
        release = threading.Event()
        stopped = threading.Event()
        sim = threading.Event()
        def fake(desk, run, project, stop, started):
            if run["mode"] == "sim":
                sim.set()
                stop.wait(5)
            else:
                stop.wait(5)
                stopped.set()
                release.wait(5)
            return {}
        with patch("service.desk.runner.execute", fake):
            try:
                d.action("A", dict(op="join", mode="sim", pid=1))
                self.assertTrue(sim.wait(2))
                self.admin("pick", id=1)
                digest = d.s["projects"][0]["digest"]
                self.admin("start", id=1, digest=digest, clear=True, scene=True,
                           confirm="UR10e " + digest[:12])
                self.admin("disconnect")
                self.assertTrue(stopped.wait(2))
                self.assertEqual(d.view("admin")["stand"], "disconnecting")
                self.devices.close.assert_not_called()
                for op in ("pause", "disconnect", "connect"):
                    with self.assertRaises(Problem):
                        self.admin(op)
                release.set()
                self.settle()
                self.devices.close.assert_called_once()
                self.assertEqual(d.s["runs"][0]["status"], "review")
                self.assertFalse(d.signals[2].is_set())
            finally:
                release.set()
                d.shutdown()


if __name__ == "__main__":
    unittest.main()
