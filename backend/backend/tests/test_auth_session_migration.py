import importlib
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest


BACKEND = Path(__file__).resolve().parents[1]
ALEMBIC_CONFIG = BACKEND / "gateway/alembic.ini"


class AuthenticationSessionMigrationTests(unittest.TestCase):
    def run_alembic(
        self,
        database_path: Path,
        revision: str,
    ):
        environment = os.environ.copy()
        environment["MEDUNO_DATABASE_URL"] = (
            f"sqlite:///{database_path}"
        )

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "alembic",
                "-c",
                str(ALEMBIC_CONFIG),
                "upgrade",
                revision,
            ],
            cwd=BACKEND,
            env=environment,
            text=True,
            capture_output=True,
        )

        if result.returncode != 0:
            self.fail(
                "Alembic upgrade failed:\n"
                + result.stdout
                + "\n"
                + result.stderr
            )

    def test_revision_extends_password_reset_head(self):
        migration = importlib.import_module(
            "gateway.alembic.versions."
            "c8e3f1a2b940_add_auth_version"
        )

        self.assertEqual(
            migration.revision,
            "c8e3f1a2b940",
        )
        self.assertEqual(
            migration.down_revision,
            "b7c2d9e4a810",
        )

    def test_real_upgrade_preserves_existing_user_at_version_zero(
        self,
    ):
        with tempfile.TemporaryDirectory(
            prefix="meduno-auth-session-migration-"
        ) as temporary:
            database_path = (
                Path(temporary) / "auth-session.db"
            )

            # Build the security-relevant users schema at the
            # previous b7 head, stamp it, then run real Alembic.
            connection = sqlite3.connect(database_path)
            connection.executescript(
                """
                CREATE TABLE users (
                    id INTEGER NOT NULL PRIMARY KEY,
                    email VARCHAR UNIQUE,
                    name VARCHAR,
                    password VARCHAR,
                    email_verified BOOLEAN
                        NOT NULL DEFAULT 0,
                    email_verified_at_ms FLOAT,
                    spoken_names_json TEXT
                        NOT NULL DEFAULT '{}'
                );

                CREATE INDEX ix_users_id
                ON users (id);

                CREATE TABLE alembic_version (
                    version_num VARCHAR(32)
                        NOT NULL PRIMARY KEY
                );

                INSERT INTO alembic_version (version_num)
                VALUES ('b7c2d9e4a810');
                """
            )

            connection.execute(
                """
                INSERT INTO users (
                    email,
                    name,
                    password,
                    email_verified,
                    email_verified_at_ms,
                    spoken_names_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    "existing.patient@example.com",
                    "Existing Patient",
                    "existing-password-hash",
                    1,
                    1_800_000_000_000.0,
                    "{}",
                ),
            )
            connection.commit()
            connection.close()

            self.run_alembic(
                database_path,
                "c8e3f1a2b940",
            )

            connection = sqlite3.connect(database_path)

            revision = connection.execute(
                "SELECT version_num FROM alembic_version"
            ).fetchone()[0]
            self.assertEqual(
                revision,
                "c8e3f1a2b940",
            )

            columns = {
                row[1]: row
                for row in connection.execute(
                    "PRAGMA table_info(users)"
                )
            }

            self.assertIn("auth_version", columns)
            self.assertEqual(
                columns["auth_version"][2].upper(),
                "INTEGER",
            )
            self.assertEqual(
                columns["auth_version"][3],
                1,
            )
            self.assertIn(
                str(columns["auth_version"][4]).strip(
                    "'\"()"
                ),
                {"0"},
            )

            existing_user = connection.execute(
                """
                SELECT
                    email,
                    name,
                    password,
                    email_verified,
                    auth_version
                FROM users
                """
            ).fetchone()

            self.assertEqual(
                existing_user,
                (
                    "existing.patient@example.com",
                    "Existing Patient",
                    "existing-password-hash",
                    1,
                    0,
                ),
            )

            connection.close()


if __name__ == "__main__":
    unittest.main()
