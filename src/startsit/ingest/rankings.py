"""Weekly consensus rankings: FantasyPros ECR as published by DynastyProcess (ffverse).

`fp_latest_weekly.csv` is FantasyPros' full weekly expert consensus for every ranked
player, overwritten in place on each scrape. Each ingest archives the scrape it sees
under its scrape_date so evaluation can later use the rankings that existed at the time.

Skill positions are ranked on PPR pages only; other formats are derived downstream
(see startsit.baseline). FantasyPros must be cited as the source wherever this is shown.

Files are read from raw.githubusercontent.com rather than through nflreadpy, whose
github.com/.../raw URLs some proxies (including the Claude Code cloud env) block.

Past scrapes: the file's git history keeps every scrape (about two a day), so the benchmark
backfill can read the rankings as they were before a past Sunday (`snapshot_before`).
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime

import polars as pl

from startsit.db import TABLES
from startsit.http import get_bytes
from startsit.names import TEAM_ALIASES

BASE_URL = "https://raw.githubusercontent.com/dynastyprocess/data/master/files"
RANKINGS_URL = f"{BASE_URL}/fp_latest_weekly.csv"
PLAYER_IDS_URL = f"{BASE_URL}/db_playerids.csv"
# The newest commit of the rankings file at or before a time, and the file as of a commit.
COMMITS_URL = (
    "https://api.github.com/repos/dynastyprocess/data/commits?path=files/fp_latest_weekly.csv&per_page=1&until={until}"
)
SNAPSHOT_URL = "https://raw.githubusercontent.com/dynastyprocess/data/{sha}/files/fp_latest_weekly.csv"

SKILL_PAGES = ["qb", "ppr-rb", "ppr-wr", "ppr-te"]
FLOAT_COLS = {"ecr": "ecr", "sd": "ecr_sd", "best": "ecr_best", "worst": "ecr_worst", "r2p_pts": "proj_ppr"}


@dataclass
class RawRankings:
    rankings: pl.DataFrame
    player_ids: pl.DataFrame


def _read_csv(url: str) -> pl.DataFrame:
    body = get_bytes(url, timeout=60)
    # Every column as text: the files use the literal "NA" for missing values.
    return pl.read_csv(io.BytesIO(body), infer_schema_length=0, null_values=["NA", ""])


def fetch(url: str = RANKINGS_URL) -> RawRankings:
    return RawRankings(rankings=_read_csv(url), player_ids=_read_csv(PLAYER_IDS_URL))


def snapshot_before(when: datetime) -> str | None:
    """The commit of the newest rankings scrape at or before `when`, or None.

    Uses $GITHUB_TOKEN when set (GitHub Actions provides one): anonymous API calls are limited
    per IP, and runners share IPs.
    """
    headers = {"Accept": "application/vnd.github+json"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    until = when.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    commits = json.loads(get_bytes(COMMITS_URL.format(until=until), headers=headers))
    return str(commits[0]["sha"]) if commits else None


def fetch_snapshot(sha: str) -> RawRankings:
    return fetch(SNAPSHOT_URL.format(sha=sha))


def infer_week(kickoff_ts: pl.Series, games: pl.DataFrame) -> int | None:
    """The week whose games fall on the most kickoff dates (US Eastern), or None.

    The file carries no week column, and an early-week scrape still lists last
    Thursday's closed game, so match every listed kickoff and take the most common week.
    """
    dates = (
        pl.DataFrame({"ts": kickoff_ts.cast(pl.Int64, strict=False)})
        .drop_nulls()
        .select(
            pl.from_epoch("ts", time_unit="s")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York")
            .dt.date()
            .cast(pl.String)
            .alias("gameday")
        )
    )
    weeks = dates.join(games.select("gameday", "week").unique(), on="gameday", how="inner")
    if weeks.is_empty():
        return None
    return int(weeks["week"].mode().sort()[-1])


def _nflverse_team(col: pl.Expr) -> pl.Expr:
    return col.replace(TEAM_ALIASES)


def infer_week_by_opponent(skill: pl.DataFrame, games: pl.DataFrame) -> int | None:
    """The week whose games pair the most listed teams with their listed opponents, or None.

    For scrapes without kickoff times (2026 week 1, and every season before 2026): each row's
    team and opponent ("at JAC", "vs. MIN"), in FantasyPros abbreviations, matched against the
    schedule's games in either direction.
    """
    if not {"team", "player_opponent"} <= set(skill.columns):
        return None
    pairs = (
        skill.select(
            _nflverse_team(pl.col("team")).alias("team"),
            _nflverse_team(pl.col("player_opponent").str.replace(r"^(vs\.?|at|@)\s*", "")).alias("opp"),
        )
        .drop_nulls()
        .unique()
    )
    sched = games.select("week", "home_team", "away_team")
    both = pl.concat(
        [
            sched.select("week", pl.col("home_team").alias("team"), pl.col("away_team").alias("opp")),
            sched.select("week", pl.col("away_team").alias("team"), pl.col("home_team").alias("opp")),
        ]
    )
    weeks = pairs.join(both, on=["team", "opp"], how="inner")
    if weeks.is_empty():
        return None
    return int(weeks["week"].mode().sort()[-1])


def build_rankings(raw: RawRankings, games: pl.DataFrame, season: int) -> pl.DataFrame:
    """One row per ranked QB/RB/WR/TE for the scrape's week, keyed to GSIS ids.

    Returns an empty frame if the scrape's games aren't in `season`'s schedule, which
    keeps a backfill of an old season from filing this week's rankings under it.
    """
    skill = raw.rankings.filter(pl.col("page").is_in(SKILL_PAGES))
    season_games = games.filter(pl.col("season") == season)
    if "player_game_kickoff_ts" in skill.columns:
        week = infer_week(skill["player_game_kickoff_ts"], season_games)
    else:  # older scrapes (and 2026 week 1) have no kickoff times
        week = infer_week_by_opponent(skill, season_games)
    if "player_game_status" not in skill.columns:  # not in scrapes before 2026
        skill = skill.with_columns(pl.lit(None, dtype=pl.String).alias("player_game_status"))
    if week is None or skill.is_empty():
        return pl.DataFrame(schema=TABLES["rankings"].polars_schema())

    id_map = (
        raw.player_ids.select("fantasypros_id", pl.col("gsis_id").alias("player_id"))
        .drop_nulls("fantasypros_id")
        .unique("fantasypros_id", keep="first")
    )
    return (
        skill.join(id_map, on="fantasypros_id", how="left")
        .select(
            pl.lit(season, dtype=pl.Int64).alias("season"),
            pl.lit(week, dtype=pl.Int64).alias("week"),
            "scrape_date",
            "fantasypros_id",
            "player_id",
            "player_name",
            pl.col("page_pos").alias("position"),
            "team",
            pl.col("player_opponent").alias("opponent"),
            *[pl.col(src).cast(pl.Float64, strict=False).alias(dst) for src, dst in FLOAT_COLS.items()],
            "pos_rank",
            "start_sit_grade",
            pl.col("player_game_status").alias("game_status"),
            pl.col("player_page_url").alias("source_url"),
        )
        .unique(["season", "week", "scrape_date", "fantasypros_id"], keep="first")
        .sort("position", "ecr")
    )
