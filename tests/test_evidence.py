import json

import numpy as np
import pytest

from skinguard.replay.evidence import INTRO, inject, packets, percent


def test_percent_uses_training_comparisons_per_channel():
    tr = np.array([[1, 9], [3, 7], [2, 8]])
    test = np.array([[2, 6], [1, 10]])
    np.testing.assert_equal(percent(tr, test), [[2/3, 0], [1/3, 1]])
    np.testing.assert_equal(percent(tr[:,0], test[:,0]), [2/3, 1/3])


def test_joint_inputs_have_no_metadata_and_leave_images_and_tail_untouched():
    names = list(map(str, range(12)))
    f = packets([0, 1, -1, 5], .7, .8, [.1]*12, [.9]*12, names)
    base = json.loads(f["N"][len(INTRO):])
    assert set(base) == {"resnet_raw", "resnet_tta", "vit_raw", "vit_tta"}
    assert base["resnet_raw"] == [.5, 0]
    extra = json.loads(f["E"][f["E"].index("{"):])
    assert extra.pop("DINOv2")[1:] == [.7, .8]
    assert extra.pop("MONET") == {k: [.1, .9] for k in names}
    assert extra == base
    msg = [dict(role="user", content=list(range(10))+[dict(type="text", text="tail")])]
    assert inject(msg, f["P"]) is msg
    for g in "NE":
        parts = inject(msg, f[g])[0]["content"]
        assert parts[:-1] == list(range(10))
        assert parts[-1]["text"] == f[g] + "\ntail"
    with pytest.raises(ValueError):
        packets([0]*4, 0, 0, [np.nan]*12, [.9]*12, names)


def test_ab_system_format_is_identical_for_all_groups():
    from skinguard.replay.readout import TAILS
    for arm in TAILS:
        msg = [dict(role="user", content=list(range(10))+[dict(type="text", text=TAILS[arm])])]
        outputs = [inject(msg, e) for e in ("", "base", "extended")]
        if arm.startswith("C"):
            assert all(len(o) == 2 and o[0]["role"] == "system" and o[0] == outputs[0][0] for o in outputs)
        else:
            assert all(len(o) == 1 for o in outputs)


def test_expected_hits_only_randomizes_ties_crossing_boundary():
    from skinguard.replay.evidence_report import uniform_hits
    s = np.array([3, 2, 2, 2, 1])
    y = np.array([1, 0, 1, 0, 1])
    assert uniform_hits(s, y, 2) == pytest.approx(1 + 1/3)
    assert uniform_hits(s, y, 4) == 2
