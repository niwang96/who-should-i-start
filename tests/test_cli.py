"""The command-line entry points and network fetchers, with every external service faked."""

import sys
import urllib.error

import pytest
from test_ingest import make_raw, snap, stat_row
from test_news import RSS
from test_rankings import rank_row
from test_rankings import raw as rankings_raw

from startsit import decide, http, llm
from startsit.db import Database
from startsit.ingest import __main__ as ingest_main
from startsit.ingest import news, rankings
from startsit.llm import FakeProvider


def seed(path):
    with Database(path) as db:
        db.upsert(
            "players",
            [
                dict(player_id="A", name="Alpha Back", position="RB", team="PHI", pfr_id=None),
                dict(player_id="B", name="Bravo Back", position="RB", team="DAL", pfr_id=None),
            ],
        )
        db.upsert(
            "games",
            [
                dict(
                    game_id="g7",
                    season=2026,
                    week=7,
                    gameday="2026-10-25",
                    gametime="13:00",
                    home_team="PHI",
                    away_team="DAL",
                    spread_line=3.0,
                    total_line=45.0,
                )
            ],
        )
        db.upsert("player_weeks", [_week("A", 6)])  # sets the latest season
        db.upsert(
            "rankings",
            [_ranking(pid, proj) for pid, proj in (("A", 12.0), ("B", 9.0))],
        )
    return str(path)


def _week(player_id, week):
    return dict(
        player_id=player_id,
        season=2026,
        week=week,
        team="PHI",
        opponent="NYG",
        offense_snaps=50,
        snap_pct=0.8,
        targets=3,
        carries=15,
        receptions=2,
        target_share=0.1,
        air_yards_share=0.0,
        wopr=0.1,
        fp_ppr=14.0,
        fp_half=13.0,
        fp_std=12.0,
        xfp_ppr=13.0,
        xfp_half=12.0,
        xfp_std=11.0,
    )


def _ranking(player_id, proj):
    return dict(
        season=2026,
        week=7,
        scrape_date="2026-10-24",
        fantasypros_id=f"fp{player_id}",
        player_id=player_id,
        player_name=player_id,
        position="RB",
        team=None,
        opponent=None,
        ecr=10.0,
        ecr_sd=1.0,
        ecr_best=5.0,
        ecr_worst=15.0,
        proj_ppr=proj,
        pos_rank="RB10",
        start_sit_grade=None,
        game_status=None,
        source_url=None,
    )


@pytest.fixture(autouse=True)
def no_reddit(monkeypatch):
    """News runs also fetch Reddit (a minute between requests); never for real in these tests."""
    monkeypatch.setattr(ingest_main.reddit, "fetch_comments", lambda db, season, now: 0)


def run_cli(monkeypatch, main, *args):
    monkeypatch.setattr(sys, "argv", ["prog", *args])
    main()


def test_decide_cli_prints_the_packet(tmp_path, monkeypatch, capsys):
    path = seed(tmp_path / "s.db")
    run_cli(monkeypatch, decide.main, "Alpha Back", "bravo back", "--db", path, "--no-llm")
    out = capsys.readouterr().out
    assert out.startswith("Week 7 2026, PPR scoring. Baseline (100% FantasyPros consensus) favors Alpha Back")
    assert "kickoff Sun 1:00 PM ET" in out


def test_cli_exits_with_a_message_for_a_bad_question(tmp_path, monkeypatch, capsys):
    path = seed(tmp_path / "s.db")
    with pytest.raises(SystemExit) as exited:
        run_cli(monkeypatch, decide.main, "Alpha Back", "Nobody", "--db", path)
    assert exited.value.code == 1 and "no player matches 'Nobody'" in capsys.readouterr().err


def test_decide_cli_with_and_without_the_ai(tmp_path, monkeypatch, capsys):
    path = seed(tmp_path / "s.db")
    run_cli(monkeypatch, decide.main, "Alpha Back", "Bravo Back", "--db", path, "--no-llm")
    assert "Start Alpha Back (medium confidence; baseline)" in capsys.readouterr().out

    answer = {
        "pick": "P1",
        "confidence": "medium",
        "factors": [
            {"text": "Higher projection.", "evidence_ids": ["E2"]},
            {"text": "Favored.", "evidence_ids": ["E3"]},
        ],
        "summary": "Alpha Back projects higher [E2] and his team is favored [E3].",
        "baseline_disagreement": "",
    }
    monkeypatch.setattr(llm, "GeminiProvider", lambda: FakeProvider(responses=[answer]))
    run_cli(monkeypatch, decide.main, "Alpha Back", "Bravo Back", "--db", path)
    out = capsys.readouterr().out
    assert "Start Alpha Back (medium confidence; llm)\n  Alpha Back projects higher [E2]" in out
    assert "  - Higher projection. [E2]" in out


def test_decide_llm_is_none_without_a_key_and_carries_visitor_limits(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with Database(tmp_path / "s.db") as db:
        assert decide.decide_llm(db) is None
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        llm = decide.decide_llm(db, visitor="v1")
        assert llm is not None and llm.visitor == "v1" and llm.visitor_limits == decide.VISITOR_LIMITS


def test_ingest_cli_runs_each_mode_with_faked_sources(tmp_path, monkeypatch, caplog):
    path = str(tmp_path / "i.db")
    raw = make_raw(stats=[stat_row("G1", 1)], snaps=[snap("P1", 1, 0.8)])
    monkeypatch.setattr(ingest_main.nflverse, "fetch", lambda season: raw)
    monkeypatch.setattr(ingest_main.rankings, "fetch", lambda: rankings_raw([rank_row("19222", "Wide Out")]))
    monkeypatch.setattr(ingest_main.news, "fetch_all", lambda: {news.Feed("RotoWire", "https://x"): RSS})
    monkeypatch.delenv("FANTASYPROS_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    run_cli(monkeypatch, ingest_main.main, "--season", "2026", "--db", path, "--only", "stats")
    assert "FANTASYPROS_API_KEY not set; projections skipped" in caplog.text
    run_cli(monkeypatch, ingest_main.main, "--season", "2026", "--db", path, "--only", "news-fetch")
    run_cli(monkeypatch, ingest_main.main, "--season", "2026", "--db", path, "--only", "news")
    assert "news extraction disabled: GEMINI_API_KEY is not set" in caplog.text
    with Database(path) as db:
        assert db.query("select count(*) as n from player_weeks")[0]["n"] == 1
        assert db.query("select count(*) as n from news_items")[0]["n"] == 1


def test_news_fetchers_skip_failing_and_empty_feeds(monkeypatch, caplog):
    bodies = {"https://ok": b"<rss/>", "https://empty": b"  ", "https://down": None}

    def fake_get(url, headers=None, timeout=30):
        if bodies[url] is None:
            raise urllib.error.URLError("down")
        return bodies[url]

    monkeypatch.setattr(news, "get_bytes", fake_get)
    feeds = [news.Feed(name, f"https://{name}") for name in ("ok", "empty", "down")]
    assert list(news.fetch_all(feeds).values()) == [b"<rss/>"]
    assert "news feed empty failed: empty response" in caplog.text and "news feed down failed" in caplog.text


def test_rankings_fetch_reads_both_files_as_text_with_na_as_null(monkeypatch):
    csv = {rankings.RANKINGS_URL: b"page,ecr\nppr-wr,NA\n", rankings.PLAYER_IDS_URL: b"fantasypros_id,gsis_id\n1,G1\n"}
    monkeypatch.setattr(rankings, "get_bytes", lambda url, timeout: csv[url])
    raw = rankings.fetch()
    assert raw.rankings.to_dicts() == [{"page": "ppr-wr", "ecr": None}]
    assert raw.player_ids.to_dicts() == [{"fantasypros_id": "1", "gsis_id": "G1"}]


def test_get_bytes_sends_the_user_agent(monkeypatch):
    sent = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"body"

    def fake_urlopen(req, timeout):
        sent.update(req.headers)
        return Response()

    monkeypatch.setattr(http.urllib.request, "urlopen", fake_urlopen)
    assert http.get_bytes("https://x", {"X-Api-Key": "k"}) == b"body"
    assert sent["User-agent"] == http.USER_AGENT and sent["X-api-key"] == "k"


@pytest.mark.parametrize(
    "last_run,now,due",
    [
        (None, "2026-10-25 09:00", True),  # never refreshed
        ("2026-10-25 10:20:00", "2026-10-25 20:00", False),  # today's refresh is done
        ("2026-10-24 10:20:00", "2026-10-25 09:59", False),  # today's isn't due before 10:00 UTC
        ("2026-10-24 10:20:00", "2026-10-25 10:05", True),  # due: the 10:17 run may never come
        ("2026-10-24 09:59:00", "2026-10-25 06:00", True),  # yesterday's was missed too
        ("2026-10-25 10:11:03.123456", "2026-10-25 23:00", False),  # Postgres timestamps
    ],
)
def test_stats_due_once_a_day_after_ten_utc(last_run, now, due):
    from datetime import UTC, datetime

    assert ingest_main.stats_due(last_run, datetime.fromisoformat(now).replace(tzinfo=UTC)) is due


def test_a_news_run_does_the_daily_refresh_when_it_is_due(tmp_path, monkeypatch, caplog):
    path = str(tmp_path / "i.db")
    raw = make_raw(stats=[stat_row("G1", 1)], snaps=[snap("P1", 1, 0.8)])
    monkeypatch.setattr(ingest_main.nflverse, "fetch", lambda season: raw)
    monkeypatch.setattr(ingest_main.rankings, "fetch", lambda: rankings_raw([rank_row("19222", "Wide Out")]))
    monkeypatch.setattr(ingest_main.news, "fetch_all", lambda: {})
    for var in ("FANTASYPROS_API_KEY", "GEMINI_API_KEY", "DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(ingest_main, "stats_due", lambda last, now: True)
    caplog.set_level("INFO")
    run_cli(monkeypatch, ingest_main.main, "--season", "2026", "--db", path, "--only", "news")
    assert "daily stats refresh is due; running it first" in caplog.text
    with Database(path) as db:
        assert db.latest_stats_run() is not None and db.query("select count(*) as n from player_weeks")[0]["n"] == 1


def test_ingest_runs_the_benchmark_only_when_due_and_with_a_key(tmp_path, monkeypatch, caplog):
    from datetime import UTC, datetime

    path = seed(tmp_path / "b.db")  # week 7, first Sunday kickoff Oct 25 1pm Eastern (17:00 UTC): due from 14:00
    calls = []
    monkeypatch.setattr(
        ingest_main.benchmark, "run", lambda db, llm, season, week, fantasypros, model: calls.append(week) or 3
    )
    with Database(path) as db:
        assert ingest_main.run_benchmark(db, 2026, datetime(2026, 10, 25, 12, 0, tzinfo=UTC)) == 0  # not yet
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        assert ingest_main.run_benchmark(db, 2026, datetime(2026, 10, 25, 14, 30, tzinfo=UTC)) == 0
        assert "benchmark skipped: GEMINI_API_KEY is not set" in caplog.text
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        assert ingest_main.run_benchmark(db, 2026, datetime(2026, 10, 25, 14, 30, tzinfo=UTC)) == 3
    assert calls == [7]


def test_the_daily_refresh_scores_finished_recommendations(tmp_path, monkeypatch, caplog):
    path = str(tmp_path / "i.db")
    raw = make_raw(stats=[stat_row("G1", 1)], snaps=[snap("P1", 1, 0.8)])
    monkeypatch.setattr(ingest_main.nflverse, "fetch", lambda season: raw)
    monkeypatch.setattr(ingest_main.rankings, "fetch", lambda: rankings_raw([rank_row("19222", "Wide Out")]))
    monkeypatch.delenv("FANTASYPROS_API_KEY", raising=False)
    caplog.set_level("INFO")
    with Database(path) as db:
        ingest_main.run_stats(db, 2026)
    assert "evaluation: 0 recommendations scored" in caplog.text


def test_snapshot_before_asks_github_for_the_newest_scrape_at_that_time(monkeypatch):
    from datetime import UTC, datetime

    calls = []

    def fake_get(url, headers=None, timeout=30):
        calls.append((url, headers))
        return b'[{"sha": "abc123"}]' if "until=2026-10-25T13:00:00Z" in url else b"[]"

    monkeypatch.setattr(rankings, "get_bytes", fake_get)
    monkeypatch.setenv("GITHUB_TOKEN", "t0ken")
    assert rankings.snapshot_before(datetime(2026, 10, 25, 13, 0, tzinfo=UTC)) == "abc123"
    assert calls[0][1]["Authorization"] == "Bearer t0ken"
    monkeypatch.delenv("GITHUB_TOKEN")
    assert rankings.snapshot_before(datetime(2026, 9, 1, tzinfo=UTC)) is None
    assert "Authorization" not in calls[1][1]

    csv = {rankings.SNAPSHOT_URL.format(sha="abc123"): b"page\nqb\n", rankings.PLAYER_IDS_URL: b"fantasypros_id\n1\n"}
    monkeypatch.setattr(rankings, "get_bytes", lambda url, timeout: csv[url])
    assert rankings.fetch_snapshot("abc123").rankings.to_dicts() == [{"page": "qb"}]


def test_ingest_backfills_one_past_week_as_of_its_sunday_morning(tmp_path, monkeypatch, caplog):
    from datetime import UTC, datetime

    import polars as pl

    from startsit.evaluate import BACKFILL

    path = seed(tmp_path / "b.db")  # week 7: Sunday Oct 25, 1pm Eastern
    tuesday, sunday = datetime(2026, 10, 27, 12, 0, tzinfo=UTC), datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    as_of = datetime(2026, 10, 25, 14, 0, tzinfo=UTC)
    runs = []
    monkeypatch.setattr(
        ingest_main.benchmark, "run", lambda db, llm, season, week, as_of, tag: runs.append((week, as_of, tag)) or 30
    )
    monkeypatch.setattr(ingest_main.rankings, "fetch_snapshot", lambda sha: f"raw@{sha}")
    snapshot = {"sha": "abc"}
    monkeypatch.setattr(ingest_main.rankings, "snapshot_before", lambda when: snapshot["sha"])
    week_of_file = {"week": 7}
    archived = [dict(_ranking("A", 11.0), scrape_date="2026-10-25")]

    def build(raw, games, season):
        assert raw == "raw@abc"
        return pl.DataFrame([dict(r, week=week_of_file["week"]) for r in archived])

    monkeypatch.setattr(ingest_main.rankings, "build_rankings", build)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with Database(path) as db:
        assert ingest_main.run_backfill(db, 2026, sunday) == 0  # Sundays belong to the live set
        saturday_night = datetime(2026, 11, 1, 0, 47, tzinfo=UTC)  # 8:47pm Eastern, but Sunday's budget
        assert ingest_main.run_backfill(db, 2026, saturday_night) == 0
        snapshot["sha"] = None
        assert ingest_main.run_backfill(db, 2026, tuesday) == 0
        snapshot["sha"], week_of_file["week"] = "abc", 6
        assert ingest_main.run_backfill(db, 2026, tuesday) == 0  # the scrape is for another week
        assert caplog.text.count("backfill week 7: no rankings scrape for that week") == 2
        week_of_file["week"] = 7
        assert ingest_main.run_backfill(db, 2026, tuesday) == 30
        assert db.latest_ranking("A", 2026, 7, through_day="2026-10-25")["proj_ppr"] == 11.0  # archived
        for _ in range(45):  # today's benchmark budget, spent
            db.record_llm_call("benchmark", "m", True, tuesday)
        assert ingest_main.run_backfill(db, 2026, tuesday) == 0
        monkeypatch.delenv("GEMINI_API_KEY")
        assert ingest_main.run_backfill(db, 2026, tuesday) == 0
        assert "benchmark skipped: GEMINI_API_KEY is not set" in caplog.text
    assert runs == [(7, as_of, BACKFILL)]


def test_backfill_waits_until_the_weeks_window_is_over(tmp_path):
    from datetime import UTC, datetime

    path = seed(tmp_path / "b.db")
    with Database(path) as db:
        assert ingest_main.run_backfill(db, 2026, datetime(2026, 10, 24, 12, 0, tzinfo=UTC)) == 0


def test_a_scrape_without_kickoff_times_has_no_week():
    import polars as pl

    from startsit.db import TABLES

    raw = rankings_raw([rank_row("19222", "Wide Out")])
    raw.rankings = raw.rankings.drop("player_game_kickoff_ts")
    games = pl.DataFrame(schema=TABLES["games"].polars_schema())
    assert rankings.build_rankings(raw, games, 2026).is_empty()


def test_history_builds_each_past_season_once_then_this_seasons_weeks_and_retrains(tmp_path, monkeypatch, caplog):
    from test_learn import training_rows, usage_world

    from startsit import history

    fetched: list[int] = []
    built: list[tuple[int, object]] = []

    def fetch(season):
        fetched.append(season)
        return make_raw(stats=[stat_row("G1", 1)], snaps=[snap("P1", 1, 0.8)])

    def build(season, load, weeks=None, player_ids=None):
        built.append((season, weeks))
        rows = training_rows(usage_world([season], weeks=weeks or range(2, 5), per_week=4, seed=season))
        return [r | dict(player_a=f"{season}{r['player_a']}", player_b=f"{season}{r['player_b']}") for r in rows]

    monkeypatch.setattr(ingest_main.nflverse, "fetch", fetch)
    monkeypatch.setattr(ingest_main.history, "build", build)
    monkeypatch.setattr(ingest_main.history, "finished_weeks", lambda db, season: [2, 3])
    monkeypatch.setattr(ingest_main.rankings, "_read_csv", lambda url: "ids")
    caplog.set_level("INFO")
    path = str(tmp_path / "h.db")
    run_cli(monkeypatch, ingest_main.main, "--season", "2026", "--db", path, "--only", "history")
    assert built == [(s, None) for s in range(history.FIRST_SEASON, 2026)] + [(2026, [2, 3])]
    assert "learned model:" in caplog.text
    with Database(path) as db:
        assert db.training_weeks(2026) == {2, 3} and db.latest_model() is not None
        # A second run builds nothing new: every season and finished week is in.
        fetched.clear()
        built.clear()
        assert ingest_main.run_history(db, 2026) == 0
        assert built == [] and fetched == [2026]


def test_the_daily_refresh_retrains_even_when_no_week_is_new(tmp_path, monkeypatch):
    from startsit import learn

    trained: list[int] = []
    monkeypatch.setattr(ingest_main.history, "finished_weeks", lambda db, season: [])
    monkeypatch.setattr(learn, "relearn", lambda db, season: trained.append(season))
    raw = make_raw(stats=[stat_row("G1", 1)], snaps=[snap("P1", 1, 0.8)])
    with Database(str(tmp_path / "l.db")) as db:
        assert ingest_main.run_learning(db, raw, 2026) == 0
    assert trained == [2026]
