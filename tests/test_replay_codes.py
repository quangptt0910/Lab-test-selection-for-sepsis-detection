"""The per-replay patient codes the engine shows a policy instead of the real ids."""

from sepsis.replay.engine import replay_codes


def test_codes_follow_the_sorted_ids_and_start_at_zero() -> None:
    assert replay_codes(["B_2", "A_1", "A_1", "A_3"]) == {
        "p000000": "A_1",
        "p000001": "A_3",
        "p000002": "B_2",
    }


def test_every_replay_restarts_its_codes() -> None:
    assert replay_codes(["B_9"]) == {"p000000": "B_9"}
