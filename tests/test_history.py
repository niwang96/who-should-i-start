import json
from datetime import UTC, datetime

import polars as pl
from test_cli import _week
from test_evidence import game, player
from test_rankings import rank_row, ts

from startsit import history
from startsit.db import Database

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
ASK = datetime(2026, 9, 20, 14, 0, tzinfo=UTC)  # week 2: 3 hours before Sunday's 1pm Eastern games
WRS = [("W0", "PHI", "18.0", "1"), ("W1", "DAL", "17.0", "2"), ("W2", "NYJ", "15.0", "3"), ("W3", "MIA", "14.0", "4")]
POINTS = {"W0": 9.0, "W1": 20.0, "W2": 12.0, "W3": 12.0}  # W2-W3 is a tie


def load(db: Database) -> None:
    """2026 weeks 1-3: weeks 1 and 2 are final; week 3 has no stats yet. Each week pairs the teams differently."""
    db.upsert(
        "games",
        [
            game(w, home, away, 3.0, 44.0, day, "13:00")
            for w, day, games in (
                (1, "2026-09-13", (("PHI", "MIA"), ("NYJ", "DAL"))),
                (2, "2026-09-20", (("PHI", "DAL"), ("NYJ", "MIA"))),
                (3, "2026-09-27", (("PHI", "NYJ"), ("MIA", "DAL"))),
            )
            for home, away in games
        ],
    )
    db.upsert("players", [player(pid, pid, "WR", team) for pid, team, _, _ in WRS])
    db.upsert(
        "player_weeks",
        [
            _week(pid, w) | dict(team=team, fp_ppr=POINTS[pid], fp_half=POINTS[pid], fp_std=POINTS[pid])
            for w in (1, 2)
            for pid, team, _, _ in WRS
        ],
    )


def scrape(week_kickoff: str = "2026-09-20T17:00:00", **kw) -> pl.DataFrame:
    rows = [
        rank_row(f"fp{pid}", pid, team=team, r2p=proj, ecr=ecr, scrape_date="2026-09-20", kickoff=week_kickoff) | kw
        for pid, team, proj, ecr in WRS
    ]
    return pl.DataFrame(rows, schema={k: pl.String for k in rows[0]})


IDS = pl.DataFrame({"fantasypros_id": [f"fp{p}" for p, *_ in WRS], "gsis_id": [p for p, *_ in WRS]})


def test_build_makes_rank_neighbor_matchups_with_features_and_points():
    asked: list[datetime] = []

    def find(when):
        asked.append(when)
        return "sha2"

    rows = history.build(2026, load, None, find, lambda sha: scrape(), IDS, NOW)
    assert asked == [ASK]  # week 2 is the only finished week from FIRST_WEEK
    assert {(r["week"], r["player_a"], r["player_b"], r["scoring"]) for r in rows} == {
        (2, "W0", "W1", "ppr"),
        (2, "W3", "W2", "half"),
    }
    first = next(r for r in rows if r["player_a"] == "W0")
    assert (first["points_a"], first["points_b"], first["baseline_pick"], first["consensus_pick"]) == (
        9.0,
        20.0,
        "W0",
        "W0",
    )
    features = json.loads(first["features_json"])
    assert features["a"]["projection"] == 18.0 and features["a"]["rank"] == -1.0
    assert features["a"]["implied"] == 23.5 and features["a"]["questionable"] == 0.0
    assert first["same_position"] == 1 and first["built_at"] == "2026-12-08T12:00:00+00:00"


def test_build_only_the_weeks_asked_for_and_skips_weeks_without_a_scrape(caplog):
    assert history.build(2026, load, [2], lambda when: None, lambda sha: scrape(), IDS, NOW) == []
    assert "no rankings scrape before it" in caplog.text


def test_finished_weeks_need_every_teams_stats():
    with Database(":memory:") as db:
        load(db)
        assert history.finished_weeks(db, 2026) == [2]
        db.execute("DELETE FROM player_weeks WHERE week = 2 AND team = 'MIA'")
        assert history.finished_weeks(db, 2026) == []


def test_pairs_skip_players_whose_game_had_started():
    with Database(":memory:") as db:
        load(db)
        db.upsert("games", [game(2, "PHI", "DAL", 3.0, 44.0, "2026-09-17", "20:15")])  # Thursday night
        from startsit.ingest import rankings

        ranked = rankings.build_rankings(rankings.RawRankings(scrape(), IDS), pl.DataFrame(db.games(2026)), 2026)
        db.upsert("rankings", ranked.to_dicts())
        assert history.pairs(db, 2026, 2, ASK) == [("W2", "W3", "ppr")]


def test_old_scrapes_without_kickoff_times_are_filed_by_opponent():
    old = scrape().drop("player_game_kickoff_ts", "player_game_status")
    old = old.with_columns(
        pl.Series("player_opponent", ["vs. DAL", "at PHI", "vs. MIA", "at NYJ"]),
        pl.Series("team", ["PHI", "DAL", "NYJ", "MIA"]),
    )
    rows = history.build(2026, load, [2], lambda when: "old", lambda sha: old, IDS, NOW)
    assert {r["week"] for r in rows} == {2}


def test_read_snapshot_reads_the_file_at_that_commit(monkeypatch):
    seen: list[str] = []

    def fake(url):
        seen.append(url)
        return pl.DataFrame({"a": ["1"]})

    from startsit.ingest import rankings

    monkeypatch.setattr(rankings, "_read_csv", fake)
    assert history.read_snapshot("abc").shape == (1, 1)
    assert seen == [rankings.SNAPSHOT_URL.format(sha="abc")]


def test_kickoff_helper_matches_the_fixture():
    assert ts("2026-09-20T17:00:00") == str(int(datetime(2026, 9, 20, 17, tzinfo=UTC).timestamp()))


def test_build_skips_a_scrape_for_another_week_and_reads_the_id_map_when_not_given(monkeypatch, caplog):
    from startsit.ingest import rankings

    monkeypatch.setattr(rankings, "_read_csv", lambda url: IDS)
    rows = history.build(2026, load, [2], lambda when: "w3", lambda sha: scrape("2026-09-27T17:00:00"), now=NOW)
    assert rows == [] and "isn't for that week" in caplog.text


def test_weeks_not_asked_for_are_skipped():
    assert history.build(2026, load, [3], lambda when: "sha", lambda sha: scrape(), IDS, NOW) == []


def test_week_rows_skip_unscored_players_and_have_no_consensus_on_equal_ranks():
    from startsit.ingest import rankings

    with Database(":memory:") as db:
        load(db)
        ranked = rankings.build_rankings(rankings.RawRankings(scrape(ecr="5"), IDS), pl.DataFrame(db.games(2026)), 2026)
        db.upsert("rankings", ranked.to_dicts())
        db.execute("DELETE FROM player_weeks WHERE week = 2 AND player_id IN ('W2', 'W3')")  # MIA/NYJ not final
        rows = history.week_rows(db, 2026, 2, ASK, NOW)
        assert [(r["player_a"], r["player_b"], r["consensus_pick"]) for r in rows] == [("W0", "W1", None)]
