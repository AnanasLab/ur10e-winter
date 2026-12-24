"""Temporary data, no hardware or jobs."""
from collections import Counter
import json
import tempfile
import unittest

from service.desk.server import server, short_code
from service.desk.state import Desk, Problem


class Teams(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Desk(tmp.name, "sim")
        self.addCleanup(self.d.db.close)

    def test_import_assignment_and_manual_changes(self):
        action = lambda **b: self.d.action("admin", b)
        plan = dict(op="importCSV", version=0,
                    csv="\ufeffИмя;Команда;Контакт\nА;Север;@a\nБ;;\nВ;;\nГ;;\nД;;\nЕ;;")
        self.assertEqual(len(action(op="preview", plan=plan)["changes"]), 6)
        self.assertFalse(self.d.s["teams"])
        action(**plan)
        with self.assertRaises(Problem):
            action(**plan)
        with self.assertRaises(Problem):
            action(op="importCSV", version=1, csv="Имя;Команда\nЖ;Восток\nБ;Юг")
        self.assertNotIn("Восток", self.d.s["teams"])
        split = dict(op="distribute", version=1, seed="123", targets=[], prefix="К", new=2)
        preview = action(op="preview", plan=split)
        action(**split)
        people = self.d.s["members"]
        self.assertEqual(sorted(Counter(p["team"] for p in people).values()), [1, 2, 3])
        self.assertEqual(people[0]["team"], "Север")
        self.assertEqual({p["key"]:p["team"] for p in preview["changes"]},
                         {p["key"]:p["team"] for p in people[1:]})
        action(op="register", version=2, key=people[0]["key"], name="А", team="К 1")
        self.assertEqual(self.d.s["members"][0]["team"], "К 1")
        action(op="removeMember", version=3, key=people[0]["key"])
        self.assertEqual(len(self.d.s["members"]), 5)
        self.assertNotIn("@a", json.dumps(self.d.view("Север")))
        with self.assertRaises(Problem):
            self.d.action("Север", dict(op="rotate", team="К 1", version=4))

    def test_codes_rotation_and_persistence(self):
        a = self.d.access
        code = self.d.action("admin", dict(op="team", name="A"))["code"]
        self.assertRegex(code, "^[A-Z2-9]{4}-[A-Z2-9]{4}$")
        with server(self.d, 0, "", False) as s:
            def login(value):
                return a.authenticate(s,"team","local",dict(code=value))[0]
            sid = login(code.lower().replace("-",""))
            self.assertEqual(a.identify(s,"team",sid), "A")
            self.d.action("admin",dict(op="rotate",version=1,team="A"))
            self.assertIsNone(a.identify(s,"team",sid))
            for _ in range(6):
                with self.assertRaises(Problem):
                    login(code)
            with self.assertRaisesRegex(Problem, "минуту"):
                login(a.invitation(self.d.s,"A"))
        with server(self.d, 0, short_code()) as s:
            data = dict(code=s.secret, password="example-pass-123", remember=True)
            sid, keep = a.authenticate(s,"admin","local",data,True)
            self.assertTrue(keep)
            self.assertFalse(a.operator_ok(s.secret,s.secret))
        d = Desk(self.d.root, "sim")
        self.addCleanup(d.db.close)
        with server(d,0,short_code()) as s:
            self.assertEqual(d.access.identify(s,"admin",sid),"admin")
            self.assertTrue(d.access.operator_ok(s.secret,data["password"]))
            self.assertEqual(d.access.invitation(d.s,"A"),a.invitation(self.d.s,"A"))
            d.access.logout(s,sid)
            self.assertIsNone(d.access.identify(s,"admin",sid))


if __name__ == "__main__":
    unittest.main()
