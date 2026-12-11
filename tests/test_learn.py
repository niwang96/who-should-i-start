import json
import random
from datetime import UTC, datetime

import pytest

from startsit import learn
from startsit.learn import Matchup, Model, Tally, WalkForward

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)


def feats(projection, rank=None, usage=None, implied=None, questionable=0.0, doubtful=0.0):
    return dict(
        projection=projection, rank=rank, usage=usage, implied=implied, questionable=questionable, doubtful=doubtful
    )


def matchup(season, week, proj_a, proj_b, points_a, points_b, usage_a=10.0, usage_b=10.0, consensus="A"):
    return Matchup(
        season=season,
        week=week,
        scoring="ppr",
        player_a="A",
        player_b="B",
        features_a=feats(proj_a, -1.0, usage_a, 22.0),
        features_b=feats(proj_b, -2.0, usage_b, 21.0),
        same_position=True,
        points_a=points_a,
        points_b=points_b,
        baseline_pick="A" if proj_a >= proj_b else "B",
        consensus_pick=consensus,
    )


def usage_world(seasons, weeks=range(2, 12), per_week=12, seed=1):
    """Projections tie-ish; the player with more usage wins 80% of the time: a pattern the
    projection misses and the model can learn."""
    rng = random.Random(seed)
    out = []
    for season in seasons:
        for week in weeks:
            for _ in range(per_week):
                ua, ub = rng.uniform(5, 20), rng.uniform(5, 20)
                pa, pb = 12.0 + rng.uniform(-0.5, 0.5), 12.0 + rng.uniform(-0.5, 0.5)
                a_wins = (ua > ub) == (rng.random() < 0.8)
                out.append(matchup(season, week, pa, pb, 15.0 if a_wins else 5.0, 5.0 if a_wins else 15.0, ua, ub))
    return out


def test_pair_vector_uses_differences_and_zero_for_missing_or_cross_position_ranks():
    a, b = feats(15.0, -3.0, None, 24.0, 1.0), feats(12.0, -5.0, 9.0, 20.0)
    assert learn.pair_vector(a, b, True) == [3.0, 2.0, 0.0, 4.0, 1.0, 0.0]
    assert learn.pair_vector(a, b, False)[1] == 0.0


def test_fit_learns_a_symmetric_model():
    model = learn.train(usage_world([2023]))
    usage = learn.FEATURES.index("usage")
    assert model.weights[usage] > 0.5 and model.trained_on == 120
    x = learn.pair_vector(feats(12.0, usage=18.0), feats(12.0, usage=6.0), True)
    p = model.probability(x)
    assert p > 0.75 and model.probability([-v for v in x]) == pytest.approx(1 - p)


def test_fit_without_rows_is_neutral():
    weights, scales = learn.fit([])
    assert weights == (0.0,) * len(learn.FEATURES) and scales == (1.0,) * len(learn.FEATURES)


def test_solve_handles_a_singular_matrix():
    assert learn._solve([[0.0, 0.0], [0.0, 2.0]], [1.0, 4.0]) == [0.0, 2.0]


def test_predict_prefers_a_player_who_can_play_and_needs_two_players():
    model = Model((1.0,) * 6, (1.0,) * 6, 10)
    assert learn.predict(model, [("A", "WR", feats(0.0)), ("B", "WR", feats(3.0))]) == learn.Prediction("B", 1.0)
    assert learn.predict(model, [("A", "WR", feats(9.0)), ("B", "WR", feats(0.0))]) == learn.Prediction("A", 1.0)
    assert learn.predict(model, [("A", "WR", feats(9.0))]) is None
    pick = learn.predict(model, [("A", "WR", feats(9.0)), ("B", "RB", feats(10.0))])
    assert pick is not None and pick.pick == "B" and pick.probability > 0.5


@pytest.mark.parametrize(("p", "expected"), [(0.9, "high"), (0.75, "high"), (0.6, "medium"), (0.59, "low")])
def test_confidence(p, expected):
    assert learn.confidence(p) == expected


def test_model_round_trips_through_json():
    model = Model((0.5, -0.1), (2.0, 1.0), 300, "2026 week 13", True, "won 10, lost 5")
    assert Model.from_json(model.to_json()) == model


def test_matchup_outcome_and_trainable():
    tie = matchup(2024, 3, 10.0, 9.0, 8.0, 8.0)
    assert tie.outcome is None and tie.winner is None and not tie.trainable
    out = matchup(2024, 3, 0.0, 9.0, 0.0, 8.0)
    assert out.winner == "B" and not out.trainable  # "start the one who isn't out" isn't a dilemma
    assert learn.learned_pick(Model((0.0,) * 6, (1.0,) * 6, 0), out) == "B"
    assert learn.learned_pick(Model((0.0,) * 6, (1.0,) * 6, 0), matchup(2024, 3, 5.0, 0.0, 1.0, 0.0)) == "A"


def test_tally_counts_hits_and_disagreements():
    t = Tally()
    t.add(matchup(2024, 3, 10.0, 9.0, 5.0, 8.0, consensus="B"), "B")  # learned and consensus right
    t.add(matchup(2024, 3, 10.0, 9.0, 9.0, 8.0, consensus=None), "B")  # learned wrong, projection right
    t.add(matchup(2024, 3, 10.0, 9.0, 8.0, 8.0), "B")  # tie: not counted
    assert (t.matchups, t.learned, t.baseline, t.consensus, t.consensus_matchups) == (2, 1, 1, 1, 1)
    assert (t.wins, t.losses) == (1, 1) and t.p_value == 0.75
    assert t.text() == (
        "learned 1/2 (50%), expert projection 1/2 (50%), expert rank 1/1 (100%); where the learned pick "
        "and the projection disagree, the learned pick won 1 and lost 1"
    )
    assert Tally().p_value == 1.0 and "learned -" in Tally().text()


def test_walk_forward_never_trains_on_what_it_predicts():
    matchups = usage_world([2022, 2023, 2026], weeks=range(2, 5))
    wf = learn.walk_forward(matchups, 2023, 2026)
    assert set(wf.by_season) == {2023, 2026}
    assert wf.overall.matchups == wf.by_season[2023].matchups + wf.by_season[2026].matchups == 72
    assert wf.overall.wins > wf.overall.losses  # usage beats the coin-flip projections
    # Nothing before the first season: no model, no picks.
    assert learn.walk_forward(usage_world([2023]), 2023, 2026).overall.matchups == 0


def test_this_seasons_first_week_is_predicted_from_past_seasons_only(monkeypatch):
    trained_on: list[set[tuple[int, int]]] = []
    real_train = learn.train

    def spy(ms):
        ms = list(ms)
        trained_on.append({(m.season, m.week) for m in ms})
        return real_train(ms)

    monkeypatch.setattr(learn, "train", spy)
    learn.walk_forward(usage_world([2025, 2026], weeks=range(2, 4)), 2026, 2026)
    assert trained_on == [{(2025, 2), (2025, 3)}, {(2025, 2), (2025, 3), (2026, 2)}]


def wf_with(wins, losses, season_wins=None, season_losses=None, season_learned=0, season_consensus=0):
    wf = WalkForward()
    wf.overall = Tally(matchups=500, wins=wins, losses=losses)
    wf.by_season[2026] = Tally(
        matchups=100,
        learned=season_learned,
        consensus=season_consensus,
        consensus_matchups=100,
        wins=wins if season_wins is None else season_wins,
        losses=losses if season_losses is None else season_losses,
    )
    return wf


@pytest.mark.parametrize(
    ("wf", "was_promoted", "promoted", "why"),
    [
        (wf_with(15, 5), False, False, "only 20 decided disagreements"),
        (wf_with(40, 38), False, False, "no clear edge"),
        (wf_with(60, 30), False, True, "in charge"),
        (wf_with(60, 30, 5, 10), False, False, "behind the experts this season"),
        (wf_with(60, 30, season_learned=50, season_consensus=55), False, False, "behind the experts this season"),
        (wf_with(60, 30), True, True, "stays in charge"),
        (wf_with(60, 30, 5, 10), True, False, "back to shadow mode"),
        (wf_with(50, 45), True, False, "back to shadow mode"),
    ],
)
def test_decide_promotion(wf, was_promoted, promoted, why):
    result, text = learn.decide_promotion(wf, 2026, was_promoted)
    assert result == promoted and why in text


def training_rows(matchups):
    return [
        dict(
            season=m.season,
            week=m.week,
            scoring=m.scoring,
            player_a=f"{m.player_a}{i}",
            player_b=f"{m.player_b}{i}",
            same_position=int(m.same_position),
            features_json=json.dumps({"a": m.features_a, "b": m.features_b}),
            points_a=m.points_a,
            points_b=m.points_b,
            baseline_pick=f"{m.baseline_pick}{i}",
            consensus_pick=f"{m.consensus_pick}{i}" if m.consensus_pick else None,
            built_at="2026-12-08T00:00:00+00:00",
        )
        for i, m in enumerate(matchups)
    ]


def test_relearn_stores_the_model_and_promotes_it_only_on_a_clear_edge(db):
    assert learn.relearn(db, 2026, NOW) is None and learn.current_model(db) is None
    db.upsert("training_matchups", training_rows(usage_world([2022, 2023, 2024, 2026], weeks=range(2, 6))))
    row = learn.relearn(db, 2026, NOW)
    assert row is not None and row["promoted"] == 1 and row["through_week"] == 5
    assert "learned model: in charge" in row["report"] and "\n2026: learned" in row["report"]
    model = learn.current_model(db)
    assert model is not None and model.promoted and model.trained_through == "2026 week 5"
    assert model.record.startswith("tested on this season's past weeks: learned")
    assert model.trained_on == 192


def test_relearn_before_this_seasons_results(db):
    db.upsert("training_matchups", training_rows(usage_world([2022, 2023], weeks=range(2, 4))))
    row = learn.relearn(db, 2026, NOW)
    assert row is not None and row["through_week"] == 0 and row["promoted"] == 0
    model = learn.current_model(db)
    assert model is not None and model.trained_through == "2025 season"
    assert model.record.startswith("tested on the seasons since 2023")
