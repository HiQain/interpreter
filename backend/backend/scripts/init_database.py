"""Prepares the gateway database for a fresh deployment.

The migration chain assumes the base tables already exist: the gateway
creates them from the models at startup, and migrations only add to
them. On an empty database `alembic upgrade head` therefore fails on the
first ALTER. This creates the schema from the models and then stamps the
migration state, so later migrations still apply cleanly.

    MEDUNO_DATABASE_URL=... python -m scripts.init_database

Safe to re-run: creating tables skips ones that exist.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def alembic_ini_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "gateway"
        / "alembic.ini"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Create the gateway schema and stamp migrations"
    )
    parser.add_argument(
        "--skip-stamp",
        action="store_true",
        help="Create tables without recording the migration state",
    )
    args = parser.parse_args(argv)

    from gateway.database import Base, engine

    # Imported for their side effect: each registers its tables on the
    # shared metadata, so create_all sees them.
    from gateway import models  # noqa: F401
    from gateway import consultation_access  # noqa: F401

    Base.metadata.create_all(bind=engine)
    created = sorted(Base.metadata.tables)
    print(f"Schema ready on {engine.url}: {', '.join(created)}")

    if args.skip_stamp:
        return 0

    from alembic import command
    from alembic.config import Config

    config = Config(str(alembic_ini_path()))
    command.stamp(config, "head")
    print("Migration state stamped at head")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
