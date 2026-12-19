"""Prompt tests run without a GPU, target labels, local receipts or patient images."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v6_mm_input import ARMS, message, evidence, key, card


class JointInputTest(unittest.TestCase):
    def setUp(self):
        obs = dict(center=0.242, blue=0.43, spread=26, red=40)
        self.r = dict(
            obs=obs,
            shuffled_obs=dict(obs, red=65),
            shuffled_card="G02",
            quality=0.655,
            good=True,
            conflict=0.196,
            images=list("01234"),
        )
        self.cards = {
            k: dict(compare=k + "提醒", question=k + "核对") for k in ["G01", "G02"]
        }

    def test_no_risk_or_label_fields_required(self):
        for arm in ARMS:
            base = message(self.r, arm, 0, self.cards)
            r = dict(
                self.r,
                y=1,
                B=0.999,
                Q=0.21,
                offset=0.44,
                id=9,
                refs=[1, 2, 3, 4],
                fold=2,
            )
            self.assertEqual(base, message(r, arm, 0, self.cards))

    def test_option_swap_and_image_order(self):
        for arm in ARMS:
            a, b = [
                message(self.r, arm, rev, self.cards)[0]["content"] for rev in [0, 1]
            ]
            self.assertEqual(a[:-1], b[:-1])
            self.assertEqual(
                [p["text"] for p in a[:-1:2]],
                ["目标", "恶性参照1", "良性参照1", "恶性参照2", "良性参照2"],
            )
            self.assertEqual([p["type"] for p in a[1::2]], ["image"] * 5)
            self.assertEqual(
                a[-1]["text"].replace("A 良性，B 恶性", "A 恶性，B 良性"), b[-1]["text"]
            )

    def test_ablation(self):
        m = {a: evidence(self.r, a, self.cards) for a in ARMS}
        self.assertEqual(card(self.r), "G01")
        self.assertEqual(m["M1"] + m["M2"], m["M3"])
        self.assertTrue(m["M4"].startswith(m["M3"]))
        self.assertEqual(m["M3"].replace("40", "65"), m["SO"])
        self.assertEqual(m["M3"].replace("G01", "G02"), m["SK"])
        self.assertNotIn(".655", evidence(dict(self.r, good=False), "M4", self.cards))
        self.assertNotIn("分歧", m["M3"])

    def test_cache(self):
        m = message(self.r, "M3", 0, self.cards)
        other = message(dict(self.r, shuffled_card="G01"), "SK", 0, self.cards)
        self.assertEqual(key(self.r, m), key(self.r, other))
        self.assertNotEqual(key(self.r, m), key(dict(self.r, images=list("01324")), m))
        self.assertNotEqual(
            key(self.r, m), key(self.r, message(self.r, "M3", 1, self.cards))
        )
        self.assertNotEqual(
            key(self.r, m), key(self.r, message(self.r, "M3", 0, self.cards, True))
        )
