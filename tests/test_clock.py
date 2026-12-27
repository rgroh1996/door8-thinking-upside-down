import numpy as np
import pytest

from beat_the_clock.clock import Belt, Speed, margin_from, simulate

BELT = Belt(seconds_per_item=1, max_hold_s=100, cost_hold=0)
OFF, SLOW = Speed(0, 0), Speed(50, 5)
Y = np.array([1, 0] * 100)
WRONG, RIGHT = np.where(Y == 1, 0.05, 0.12), np.where(Y == 1, 0.99, 0.01)


def total(policy, belt=BELT, second=SLOW, **k):
    return simulate(policy, Y, WRONG, RIGHT, OFF, second, belt, **k)[0].sum()


def test_waiting_for_thinking_ships_the_first_items_blind():
    _, log = simulate("ship_blind", Y, WRONG, RIGHT, OFF, SLOW, BELT)
    assert log["escaped"].sum() == Y[:50].sum()
    assert not log["escaped"][50:].any()


def test_chute_uses_second_look_only_if_it_arrives_in_time():
    assert total("chute") == 0
    late = Speed(10_000, 5)
    assert total("chute", second=late) == total("reflex")


def test_item_waits_exactly_until_the_limit():
    # Item 0 needs 50 + 5 seconds.
    for hold, used in ((55, True), (54.9, False)):
        b = Belt(seconds_per_item=1, max_hold_s=hold)
        _, log = simulate("chute", Y, WRONG, RIGHT, OFF, SLOW, b)
        assert log["second_used"][0] == used


def test_full_chute_falls_back_to_the_standard_decision():
    b = Belt(seconds_per_item=1, max_hold_s=100, chute_slots=3)
    _, log = simulate("chute", Y, WRONG, RIGHT, OFF, SLOW, b)
    assert log["held"][:50].sum() == 3
    assert (log["scrap"][3:50] == (WRONG[3:50] >= b.threshold)).all()


def test_holding_costs_money_even_when_the_second_look_is_late():
    b = Belt(seconds_per_item=1, max_hold_s=1, cost_hold=0.5)
    c_chute = simulate("chute", Y, WRONG, RIGHT, OFF, SLOW, b)[0].sum()
    c_reflex = simulate("reflex", Y, WRONG, RIGHT, OFF, SLOW, b)[0].sum()
    assert c_chute > c_reflex


def test_identical_models_make_the_chute_pointless():
    c = simulate("chute", Y, WRONG, WRONG, OFF, SLOW, BELT)[0]
    assert np.array_equal(c, simulate("reflex", Y, WRONG, WRONG, OFF, SLOW, BELT)[0])


def test_margin_sends_the_wanted_share():
    p = np.random.default_rng(0).uniform(0.001, 0.999, 5000)
    b = Belt(chute_share=0.2)
    _, log = simulate("chute", np.zeros(5000), p, p, OFF, Speed(0, 0), b, margin_from(p, b))
    assert log["held"].mean() == pytest.approx(0.2, abs=0.01)


def test_unknown_policy_is_an_error():
    with pytest.raises(ValueError):
        total("magic")
