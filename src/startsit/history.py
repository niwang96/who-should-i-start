"""Past matchups for the learned model (`startsit.learn`): five past seasons, plus this season's
finished weeks, built exactly like live questions.

For each season, nflverse data is loaded into a throwaway in-memory SQLite database with the
normal ingest code. Then, for every week from FIRST_WEEK on:

- the ask time is the benchmark's (`benchmark.benchmark_time`: 3 hours before the first Sunday
  kickoff at noon Eastern or later), like a manager setting a lineup on Sunday morning;
- the newest FantasyPros rankings scrape before then is read from the rankings file's git
  history (`rankings.snapshot_before`) and filed under its week (older scrapes have no kickoff
  times; `rankings.infer_week_by_opponent`); a week whose scrape is for another week is skipped;
- neighbors in the expert ranks are paired per position (non-overlapping, down to DEPTH), skipping
  players whose game had already started, with the scoring formats cycling;
- each pair goes through `evidence.build_packet` as of the ask time, so the model's inputs
  (`evidence.player_features`) are computed by the same code as for a live question;
- the actual points come from the week's stats (`evaluate.actual_points`).

Past seasons have no news, Reddit votes or expert splits, and their weekly roster status may
reflect later changes; the features don't use the first three, and the last is the same caveat as
the benchmark backfill.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from datetime import UTC, datetime

import polars as pl

from startsit import benchmark
from startsit.db import TABLES, Database, TrainingRow, utc_day, utc_iso
from startsit.evaluate import actual_points
from startsit.evidence import build_packet
from startsit.ingest import rankings
from startsit.scoring import SCORINGS, Scoring

log = logging.getLogger("startsit.history")

FIRST_WEEK = 2  # week 1 has no usage history yet
LAST_WEEK = 18
# Ranked players per position that are paired with a neighbor: roughly every plausible starter.
DEPTH = {"QB": 30, "RB": 60, "WR": 80, "TE": 30}
# Seasons with the rankings file's history (it starts in August 2021).
FIRST_SEASON = 2021

SnapshotFinder = Callable[[datetime], str | None]
SnapshotReader = Callable[[str], pl.DataFrame]


def read_snapshot(sha: str) -> pl.DataFrame:
    """The rankings file at a past commit (every column as text, like `rankings.fetch`)."""
    return rankings._read_csv(rankings.SNAPSHOT_URL.format(sha=sha))


def pairs(db: Database, season: int, week: int, ask: datetime) -> list[tuple[str, str, Scoring]]:
    """(player_a, player_b, scoring): neighbors in the expert ranks per position whose games hadn't
    started at `ask`; who's listed first alternates and the formats cycle, as in the benchmark."""
    ranked = [
        r
        for r in db.rankings_for_week(season, week, through_day=utc_day(ask))
        if r["player_id"] is not None and r["ecr"] is not None and r["proj_ppr"] is not None
    ]
    out: list[tuple[str, str, Scoring]] = []
    for position, depth in DEPTH.items():
        rows = sorted((r for r in ranked if r["position"] == position), key=lambda r: r["ecr"] or 0.0)[:depth]
        ids = [pid for r in rows if benchmark.not_started(db, pid := str(r["player_id"]), season, week, ask)]
        for a, b in zip(ids[0::2], ids[1::2], strict=False):
            n = len(out)
            first, second = (a, b) if n % 2 == 0 else (b, a)
            out.append((first, second, SCORINGS[n % len(SCORINGS)]))
    return out


def finished_weeks(db: Database, season: int) -> list[int]:
    """Weeks from FIRST_WEEK whose every game has stats in the database (so all points are known)."""
    weeks = []
    for week in range(FIRST_WEEK, LAST_WEEK + 1):
        games = db.week_games(season, week)
        teams = {t for g in games for t in (g["home_team"], g["away_team"])}
        if teams and all(db.team_has_stats(season, week, t) for t in teams):
            weeks.append(week)
    return weeks


def week_rows(db: Database, season: int, week: int, ask: datetime, now: datetime) -> list[TrainingRow]:
    """Training rows for one week, from a database holding that week's rankings scrape."""
    rows: list[TrainingRow] = []
    for a, b, scoring in pairs(db, season, week, ask):
        packet = build_packet(db, [a, b], scoring, season, week, as_of=ask)
        pa, pb = packet.players
        points = [
            actual_points(db, {"player_id": p.player_id, "team": p.team}, season, week, scoring) for p in packet.players
        ]
        if points[0] is None or points[1] is None:
            continue
        consensus = None
        if pa.ecr is not None and pb.ecr is not None and pa.ecr != pb.ecr and pa.position == pb.position:
            consensus = a if pa.ecr < pb.ecr else b
        rows.append(
            TrainingRow(
                season=season,
                week=week,
                scoring=scoring,
                player_a=a,
                player_b=b,
                same_position=int(pa.position == pb.position),
                features_json=json.dumps({"a": pa.features, "b": pb.features}),
                points_a=points[0],
                points_b=points[1],
                baseline_pick=packet.baseline_pick,
                consensus_pick=consensus,
                built_at=utc_iso(now),
            )
        )
    return rows


def build(
    season: int,
    load: Callable[[Database], object],
    weeks: Iterable[int] | None = None,
    find_snapshot: SnapshotFinder = rankings.snapshot_before,
    read: SnapshotReader = read_snapshot,
    player_ids: pl.DataFrame | None = None,
    now: datetime | None = None,
) -> list[TrainingRow]:
    """Training rows for `season`'s finished weeks (or just `weeks`).

    `load` fills a fresh in-memory database with the season's nflverse data (the ingest's
    `run(db, raw, season)`); `player_ids` maps FantasyPros ids to GSIS ids (read once if omitted).
    """
    now = now or datetime.now(UTC)
    if player_ids is None:
        player_ids = rankings._read_csv(rankings.PLAYER_IDS_URL)
    out: list[TrainingRow] = []
    with Database(":memory:") as db:
        load(db)
        games = pl.DataFrame(db.games(season), schema=TABLES["games"].polars_schema())
        wanted = set(weeks) if weeks is not None else None
        for week in finished_weeks(db, season):
            if wanted is not None and week not in wanted:
                continue
            ask = benchmark.benchmark_time(db.week_games(season, week))
            sha = find_snapshot(ask) if ask else None
            if ask is None or sha is None:
                log.warning("history %s week %s: no Sunday ask time or no rankings scrape before it", season, week)
                continue
            ranked = rankings.build_rankings(rankings.RawRankings(read(sha), player_ids), games, season)
            if ranked.is_empty() or int(ranked["week"][0]) != week:
                log.warning("history %s week %s: the scrape before %s isn't for that week", season, week, ask)
                continue
            db.upsert("rankings", ranked.to_dicts())
            rows = week_rows(db, season, week, ask, now)
            log.info("history %s week %s: %s matchups", season, week, len(rows))
            out += rows
    return out
