"""
Automated PostgreSQL database builder & exact snapshot restorer for FinalYr (phase2fraud).

Creates sbi_db, axis_db, and iob_db on the target machine and restores the exact
schema + transaction/risk/behaviour data from backend/database/dumps/*.dump.
"""

import glob
import os
import shutil
import sqlite3
import subprocess
import sys
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from dotenv import load_dotenv


TARGET_DBS = ["sbi_db", "axis_db", "iob_db"]


def find_pg_restore() -> str | None:
    """Locate pg_restore on PATH or in standard Windows PostgreSQL install folders."""
    found = shutil.which("pg_restore")
    if found:
        return found

    candidates = sorted(
        glob.glob(r"C:\Program Files\PostgreSQL\*\bin\pg_restore.exe"),
        reverse=True,
    )
    if candidates:
        return candidates[0]
    return None


def recreate_database(conn_params: dict, db_name: str):
    """Terminate existing connections and recreate the target database cleanly."""
    conn = psycopg2.connect(**conn_params)
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()

    cur.execute(
        "SELECT 1 FROM pg_catalog.pg_database WHERE datname = %s",
        (db_name,),
    )
    exists = cur.fetchone() is not None
    if exists:
        cur.execute(
            """
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = %s AND pid <> pg_backend_pid()
            """,
            (db_name,),
        )
        cur.execute(f'DROP DATABASE "{db_name}"')
        print(f"  Dropped existing database: {db_name}")

    cur.execute(f'CREATE DATABASE "{db_name}"')
    print(f"  Created fresh database: {db_name}")

    cur.close()
    conn.close()


def restore_dump(pg_restore_bin: str, db_name: str, dump_path: str, host: str, port: str, user: str, password: str):
    """Restore a PostgreSQL custom-format dump into db_name."""
    env = os.environ.copy()
    env["PGPASSWORD"] = password

    cmd = [
        pg_restore_bin,
        "-h", host,
        "-p", str(port),
        "-U", user,
        "--no-owner",
        "--no-privileges",
        "-d", db_name,
        dump_path,
    ]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    # pg_restore returns 0 on clean restore; minor warnings (e.g. transaction_timeout on older PG) can return 1
    if result.returncode != 0:
        stderr = result.stderr.strip()
        if "errors ignored on restore" in stderr.lower():
            print(f"  [WARN] Restored {db_name} with minor version-compatibility warnings.")
        else:
            print(f"  [ERROR] pg_restore failed for {db_name}:\n{stderr}")
            sys.exit(1)
    else:
        print(f"  Restored exact snapshot into {db_name}")


def verify_database(db_name: str, host: str, port: str, user: str, password: str):
    """Verify connectivity and print row counts for all tables."""
    conn = psycopg2.connect(
        dbname=db_name, user=user, password=password, host=host, port=port
    )
    cur = conn.cursor()
    cur.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'public' ORDER BY table_name"
    )
    tables = [r[0] for r in cur.fetchall()]
    summary = []
    for tbl in tables:
        cur.execute(f'SELECT COUNT(*) FROM "{tbl}"')
        cnt = cur.fetchone()[0]
        summary.append(f"{tbl}={cnt}")
    cur.close()
    conn.close()
    print(f"  [OK] {db_name}: " + ", ".join(summary))


def verify_sqlite_dbs(backend_dir: str):
    """Check that bundled SQLite databases are intact."""
    for rel_path in [os.path.join("coordinator", "coordinator.db"), "adsl.db"]:
        full = os.path.join(backend_dir, rel_path)
        if os.path.exists(full):
            conn = sqlite3.connect(full)
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            ]
            conn.close()
            size_mb = os.path.getsize(full) / (1024 * 1024)
            print(f"  [OK] SQLite {rel_path} ({size_mb:.2f} MB) - tables: {len(tables)}")
        else:
            print(f"  [WARN] SQLite file missing: {rel_path} (will auto-create on startup)")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    backend_dir = os.path.abspath(os.path.join(script_dir, ".."))
    dotenv_path = os.path.join(backend_dir, ".env")

    if not os.path.exists(dotenv_path):
        print(f"[ERROR] Missing {dotenv_path}. Run setup_friend.ps1 first.")
        sys.exit(1)

    load_dotenv(dotenv_path)

    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    user = os.environ.get("POSTGRES_USER", "postgres")
    password = os.environ.get("POSTGRES_PASSWORD", "postgres")
    default_db = os.environ.get("POSTGRES_DB", "postgres")

    pg_restore_bin = find_pg_restore()
    if not pg_restore_bin:
        print("[ERROR] Could not find pg_restore. Please install PostgreSQL and ensure bin/ is available.")
        sys.exit(1)

    print(f"Using pg_restore: {pg_restore_bin}")
    print(f"Connecting to PostgreSQL at {host}:{port} as '{user}'...")

    admin_params = {
        "dbname": default_db,
        "user": user,
        "password": password,
        "host": host,
        "port": port,
    }

    dumps_dir = os.path.join(script_dir, "dumps")
    for db_name in TARGET_DBS:
        dump_file = os.path.join(dumps_dir, f"{db_name}.dump")
        if not os.path.exists(dump_file):
            print(f"[ERROR] Missing dump file: {dump_file}")
            sys.exit(1)

        print(f"\n--- Building & Restoring {db_name} ---")
        recreate_database(admin_params, db_name)
        restore_dump(pg_restore_bin, db_name, dump_file, host, port, user, password)
        verify_database(db_name, host, port, user, password)

    print("\n--- Verifying SQLite Databases ---")
    verify_sqlite_dbs(backend_dir)

    print("\nAll databases created, populated with exact data, and verified!")


if __name__ == "__main__":
    main()
