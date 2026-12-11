"""Step 6a: the weekly benchmark set, so the evaluation has enough matchups to mean something.

Real questions are too few for meaningful hit rates, so once a week the ingest job asks the AI
about 30 close matchups: same position, neighbors in the consensus ranks, from the range
where start/sit decisions are hard. Up to NEWS_PAIRS of them pair a player with definite news
this week (a role change, an activation, a teammate's role change) with his closest neighbor in
the ranks: the only evidence the AI may use to go against the projection, which plain neighbor
pairs almost never have (no fact-based override in weeks 9 to 11). They go through the normal decide path (validation,
cache, budget) and are logged as recommendations with visitor = "benchmark", which every
report keeps apart from real users.

Timing: three hours before the Sunday main slate (the first Sunday kickoff at noon Eastern or
later), when most news is in, like a user setting a lineup on Sunday morning. Players whose
game has already kicked off (Thursday, or a morning international game) are left out.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta

from startsit import experts, learn
from startsit.db import Database, GameRow, RankingRow, utc_day, utc_iso, utc_now
from startsit.decide import decide, record_recommendation
from startsit.evaluate import BACKFILL, BENCHMARK
from startsit.evidence import EASTERN, NEWS_LOOKBACK, Question, build_packet, kickoff, this_week_since
from startsit.ingest.projections import FantasyProsClient
from startsit.llm import BudgetedLLM
from startsit.scoring import SCORINGS, Scoring

log = logging.getLogger("startsit.benchmark")

# Neighbor matchups per position, and the position rank where pairs start (1-based): borderline starters.
PAIRS = {"QB": 3, "RB": 8, "WR": 10, "TE": 4}
WINDOW_START = {"QB": 10, "RB": 15, "WR": 20, "TE": 6}
# Matchups for players with definite news this week, best ranked first, from players ranked within
# NEWS_DEPTH at their position (plausible starters). Fewer when the week has less such news.
NEWS_PAIRS = 5
NEWS_DEPTH = {"QB": 24, "RB": 48, "WR": 60, "TE": 24}


def max_matchups() -> int:
    """The most matchups a set asks."""
    return sum(PAIRS.values()) + NEWS_PAIRS


LEAD_TIME = timedelta(hours=3)  # before the Sunday main slate: 10am Eastern for the 1pm games
MAIN_SLATE_HOUR = 12  # Eastern; earlier Sunday kickoffs are international morning games
# The backfill's first week: 2026 week 1 rankings scrapes have no kickoff times, so their week
# can't be told (startsit.ingest.rankings.build_rankings).
BACKFILL_FROM_WEEK = 2
# Seconds of pause per AI call made (a validation retry is a second call): at most 4 of the
# shared 12/minute, leaving the rest for real users on Sunday mornings, their busiest time.
# A set takes ~8 minutes.
CALL_SPACING = 15.0
# Fallbacks where the AI never answered (busy, over a limit, unreachable): the set stops there
# and a later run resumes it, rather than logging baseline picks as the AI's.
NOT_ANSWERED = {"unavailable", "daily_limit", "busy", "visitor_limit", "slow"}
TAGS = (BENCHMARK, BACKFILL)

Matchup = tuple[str, str, Scoring]


def marker(tag: str) -> str:
    """The ingest_runs source recorded when a set is complete."""
    return f"benchmark:{tag}"


def benchmark_time(games: list[GameRow]) -> datetime | None:
    """When the week's benchmark is due: LEAD_TIME before the Sunday main slate (else the first kickoff)."""
    kicks = [k for g in games if (k := kickoff(g)) is not None]
    sundays = [k for k in kicks if (local := k.astimezone(EASTERN)).weekday() == 6 and local.hour >= MAIN_SLATE_HOUR]
    pool = sundays or kicks
    return min(pool) - LEAD_TIME if pool else None


def done(db: Database, season: int, week: int) -> bool:
    """Whether the week's set is complete, live or backfilled (a partial set is resumed, not redone)."""
    return db.has_run([marker(tag) for tag in TAGS], season, week)


def asked(db: Database, season: int, week: int) -> set[tuple[frozenset[str], str]]:
    """The week's benchmark questions already logged (either tag), as (players, scoring)."""
    return {(frozenset(json.loads(q["player_ids"])), q["scoring"]) for q in db.questions_asked(season, week, TAGS)}


def calls_needed(db: Database, season: int, week: int) -> int:
    """AI calls the week's set still needs, at least one each (retries aside)."""
    return max(1, max_matchups() - len(asked(db, season, week)))


def due(db: Database, season: int, week: int, now: datetime) -> bool:
    """Whether to ask the week's set now: in the LEAD_TIME window before the main slate, if not done.

    A window that passed unused (dropped runs) is left to the backfill, which asks as of its start.
    """
    if done(db, season, week):
        return False
    when = benchmark_time(db.week_games(season, week))
    return when is not None and when <= now < when + LEAD_TIME


def backfill_week(db: Database, season: int, through_week: int, now: datetime) -> tuple[int, datetime] | None:
    """The newest week up to `through_week` whose benchmark window has passed without a set, and its as-of time."""
    for week in range(through_week, BACKFILL_FROM_WEEK - 1, -1):
        when = benchmark_time(db.week_games(season, week))
        if when is not None and now >= when + LEAD_TIME and not done(db, season, week):
            return week, when
    return None


def player_team(db: Database, player_id: str, season: int, week: int) -> str | None:
    """The player's team that week: the week's roster team, else his current team."""
    roster = db.roster_status(player_id, season, week)
    player = db.player(player_id)
    return (roster and roster["team"]) or (player and player["team"]) or None


def not_started(db: Database, player_id: str, season: int, week: int, now: datetime) -> bool:
    """Whether the player has a game this week that hasn't kicked off (by that week's roster team)."""
    team = player_team(db, player_id, season, week)
    game = db.team_game(season, week, team) if team else None
    start = kickoff(game) if game else None
    return start is not None and start > now


def with_news(db: Database, season: int, week: int, now: datetime) -> tuple[set[str], set[str]]:
    """This week's definite news (`Database.definite_news`, after each team's previous game): the
    players it's about, and the teams with a role change (news for each of their players' team facts)."""
    q = Question(season, week, "ppr", now)
    cutoffs: dict[str | None, str] = {}
    players: set[str] = set()
    teams: set[str] = set()
    for row in db.definite_news(utc_iso(now - NEWS_LOOKBACK), utc_iso(now)):
        team = row["team"]
        if team not in cutoffs:
            cutoffs[team] = this_week_since(db, team, q)
        if row["published_at"] < cutoffs[team]:
            continue
        players.add(row["player_id"])
        if team and row["event"] == "role_change":
            teams.add(team)
    return players, teams


def ruled_out(db: Database, player_id: str, team: str | None, q: Question) -> bool:
    """Whether this week's news rules the player out (the baseline already zeroes him: no dilemma)."""
    status = db.latest_news_status(player_id, this_week_since(db, team, q), utc_iso(q.as_of))
    return status is not None and status["game_status"] == "out"


def news_matchups(
    db: Database,
    by_position: dict[str, list[RankingRow]],
    season: int,
    week: int,
    now: datetime,
    taken: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Up to NEWS_PAIRS (player with definite news this week, his closest neighbor in the ranks), best
    ranked first, leaving out pairs already `taken`."""
    news_players, news_teams = with_news(db, season, week, now)
    if not news_players:
        return []
    q = Question(season, week, "ppr", now)
    candidates: list[tuple[float, str, str]] = []  # (ecr, player, partner)
    for position, rows in by_position.items():
        for i, r in enumerate(rows[: NEWS_DEPTH.get(position, 0)]):
            pid = str(r["player_id"])
            team = player_team(db, pid, season, week)
            if pid not in news_players and team not in news_teams:
                continue
            if ruled_out(db, pid, team, q):
                continue
            neighbors = [n for n in (rows[i - 1] if i else None, rows[i + 1] if i + 1 < len(rows) else None) if n]
            if not neighbors:
                continue
            ecr = r["ecr"] or 0.0
            partner = min(neighbors, key=lambda n: abs((n["ecr"] or 0.0) - ecr))
            candidates.append((ecr, pid, str(partner["player_id"])))
    pairs: list[tuple[str, str]] = []
    seen = [{*p} for p in taken]
    for _, a, b in sorted(candidates):
        if len(pairs) == NEWS_PAIRS:
            break
        if {a, b} not in seen:
            pairs.append((a, b))
            seen.append({a, b})
    return pairs


def matchups(db: Database, season: int, week: int, now: datetime) -> list[Matchup]:
    """Neighbors in the consensus ranks per position, then players with definite news this week
    (`news_matchups`), cycling through the scoring formats."""
    ranked = [
        r
        for r in db.rankings_for_week(season, week, through_day=utc_day(now))
        if r["player_id"] is not None and r["ecr"] is not None and r["proj_ppr"] is not None
    ]
    pairs: list[tuple[str, str]] = []
    by_position: dict[str, list[RankingRow]] = {}  # players whose game hasn't started, best ranked first
    for position, count in PAIRS.items():
        rows = sorted((r for r in ranked if r["position"] == position), key=lambda r: r["ecr"] or 0.0)
        playing = {str(r["player_id"]) for r in rows if not_started(db, str(r["player_id"]), season, week, now)}
        by_position[position] = [r for r in rows if str(r["player_id"]) in playing]
        ids = [pid for r in rows[WINDOW_START[position] - 1 :] if (pid := str(r["player_id"])) in playing]
        pairs += list(zip(ids[0::2], ids[1::2], strict=False))[:count]
    news = news_matchups(db, by_position, season, week, now, taken=pairs)
    if news:
        log.info("week %s: %s news pairs", week, len(news))
    pairs += news
    out: list[Matchup] = []
    for n, (a, b) in enumerate(pairs):
        # Alternate who's listed first, so a bias toward the first player can't look like skill.
        first, second = (a, b) if n % 2 == 0 else (b, a)
        out.append((first, second, SCORINGS[n % len(SCORINGS)]))
    return out


def run(
    db: Database,
    llm: BudgetedLLM,
    season: int,
    week: int,
    as_of: datetime | None = None,
    tag: str = BENCHMARK,
    clock: Callable[[], datetime] = utc_now,
    sleep: Callable[[float], None] = time.sleep,
    fantasypros: FantasyProsClient | None = None,
    model: learn.Model | None = None,
) -> int:
    """Ask the AI the week's benchmark matchups and log the answers; returns how many were logged.

    `as_of` (default now) is when the questions count as asked: the backfill passes a past Sunday
    morning, so the packets hold only what was known then. Budget checks use the real clock.
    Questions already logged for the week are skipped, so an interrupted set resumes. The set is
    marked complete only if every matchup was asked; it stops early (and logs nothing for the
    matchup) when the budget is spent or the AI doesn't answer. With a `fantasypros` client, each
    matchup's expert split is fetched first when the daily cap allows (`startsit.experts`). The
    learned `model` is used for the live set only: it was trained on past weeks' results, so for a
    backfilled week it would have seen the answers.
    """
    asked_at = as_of or clock()
    already = asked(db, season, week)
    logged, pause, complete = 0, 0.0, True
    for a, b, scoring in matchups(db, season, week, asked_at):
        if (frozenset((a, b)), scoring) in already:
            continue
        if llm.remaining(clock()) <= 0:
            log.warning("%s week %s: budget spent after %s matchups; a later run resumes", tag, week, logged)
            complete = False
            break
        if pause:
            sleep(pause)
        before = llm.remaining(clock())
        experts.ensure(db, fantasypros, season, week, [a, b], clock())
        # The live set's question is asked now, after its split was fetched (a time fixed at the
        # start of the run would hide every split fetched since, as no-peeking data).
        question_at = as_of or clock()
        packet = build_packet(db, [a, b], scoring, season, week, as_of=question_at, model=None if as_of else model)
        decision = decide(db, packet, llm)
        pause = CALL_SPACING * max(0, before - llm.remaining(clock()))
        if decision.fallback in NOT_ANSWERED:
            log.warning(
                "%s week %s: stopped after %s matchups (%s); a later run resumes", tag, week, logged, decision.note
            )
            complete = False
            break
        record_recommendation(db, packet, decision, tag, created_at=question_at)
        logged += 1
    if complete:
        db.record_run(marker(tag), season, week, logged)
    log.info("%s week %s: %s matchups%s", tag, week, logged, "" if complete else " (incomplete)")
    return logged
