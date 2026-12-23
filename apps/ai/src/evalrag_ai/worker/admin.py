"""Read-only queue overview:  python -m evalrag_ai.worker.admin [status] [--dead N]

Shows how many jobs are in each state, how stale the running ones are, and the latest failed/dead jobs with their errors.
It changes nothing.
"""
from __future__ import annotations

import argparse
import sys

import psycopg

from evalrag_ai.core.config import SettingsError, load_settings
from evalrag_ai.db.tenant import connect


def collect(conn: psycopg.Connection, stale_after: float, dead_limit: int = 10) -> dict:
    counts = conn.execute("SELECT type, status, count(*) AS n FROM jobs GROUP BY type, status ORDER BY type, status").fetchall()
    due = conn.execute(
        "SELECT count(*) AS n, COALESCE(max(EXTRACT(EPOCH FROM (now() - run_after))), 0)::float8 AS oldest FROM jobs WHERE status = 'queued' AND run_after <= now()"
    ).fetchone()
    waiting = conn.execute("SELECT count(*) AS n FROM jobs WHERE status = 'queued' AND run_after > now()").fetchone()["n"]
    running = conn.execute(
        """SELECT count(*) AS n,
                  count(*) FILTER (WHERE COALESCE(heartbeat_at, locked_at, created_at) < now() - make_interval(secs => %s)) AS stale
           FROM jobs WHERE status = 'running'""",
        (stale_after,),
    ).fetchone()
    problems = conn.execute(
        """SELECT id, type, status, attempts, max_attempts, finished_at, left(COALESCE(last_error, ''), 160) AS last_error
           FROM jobs WHERE status IN ('failed', 'dead') ORDER BY finished_at DESC NULLS LAST LIMIT %s""",
        (dead_limit,),
    ).fetchall()
    return {"counts": counts, "due": due, "waiting_retry": waiting, "running": running, "problems": problems}


def render(info: dict) -> str:
    lines = ["Jobs by type and status:"]
    lines += [f"  {r['type']:<18} {r['status']:<10} {r['n']}" for r in info["counts"]] or ["  (no jobs)"]
    lines.append(f"Due now (queued): {info['due']['n']}   oldest waiting: {info['due']['oldest']:.0f}s   waiting for a retry delay: {info['waiting_retry']}")
    lines.append(f"Running: {info['running']['n']}   without a recent heartbeat (the reaper will recover them): {info['running']['stale']}")
    if info["problems"]:
        lines.append("Latest failed / dead jobs:")
        for p in info["problems"]:
            lines.append(f"  {p['id']}  {p['status']:<6} attempts={p['attempts']}/{p['max_attempts']}  {p['last_error']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalrag_ai.worker.admin")
    parser.add_argument("command", nargs="?", default="status", choices=["status"])
    parser.add_argument("--dead", type=int, default=10, help="how many failed/dead jobs to list")
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 1
    conn = connect(settings.database_url_worker.get_secret_value())
    try:
        print(render(collect(conn, settings.stale_job_seconds, args.dead)))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
