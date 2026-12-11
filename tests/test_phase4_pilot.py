import pytest

from skinguard.phase4_pilot import bounded_panel, pilot_envelope
from skinguard.runtime import tie


def test_bounded_panel_is_label_blind_order_invariant_and_drops_positives():
    rows = [{"id": str(n), "base": 0, "y": n % 2} for n in range(40)]
    rows.append({"id": "base-positive", "base": 1, "y": 0})
    baseline = bounded_panel(rows, 20)
    assert list(baseline) == sorted((str(n) for n in range(40)), key=tie)[:20]
    assert baseline == bounded_panel(reversed(rows), 20)
    assert bounded_panel([dict(row, y=0) for row in rows], 20).keys() == baseline.keys()


def test_envelope_charges_each_remote_terminal_and_retry_within_canonical_capacity():
    assert pilot_envelope(20, ["E2", "E4"], 3, remaining=25) == {
        "n": 20, "k": 4, "b": 10, "per_arm_ceiling": 11,
        "shared_retries": 3, "charged_ceiling": 25, "fits_remaining": True}
    assert not pilot_envelope(20, ["E2", "E4"], 3, remaining=24)["fits_remaining"]
    with pytest.raises(ValueError):
        pilot_envelope(20, ["E2", "E2"], 3, remaining=25)
