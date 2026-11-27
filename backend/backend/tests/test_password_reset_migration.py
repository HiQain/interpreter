import importlib
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from gateway.models import PasswordResetToken, User
from gateway.password_reset import PasswordResetService


BACKEND = Path(__file__).resolve().parents[1]
ALEMBIC_CONFIG = BACKEND / "gateway/alembic.ini"
TEST_SECRET = (
    "password-reset-migration-test-secret-"
    "with-more-than-thirty-two-bytes"
)


class PasswordResetMigrationTests(unittest.TestCase):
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

    def test_revision_extends_email_verification_head(
        self,
    ):
        migration = importlib.import_module(
            "gateway.alembic.versions."
            "b7c2d9e4a810_add_password_reset_tokens"
        )

        self.assertEqual(
            migration.revision,
            "b7c2d9e4a810",
        )
        self.assertEqual(
            migration.down_revision,
            "a6d4e91f2c70",
        )

    def test_real_upgrade_preserves_user_and_token_flow(
        self,
    ):
        with tempfile.TemporaryDirectory(
            prefix="meduno-password-reset-migration-"
        ) as temporary:
            database_path = (
                Path(temporary)
                / "password-reset.db"
            )


            # The historical chain begins after the original
            # users table already existed. Build the exact
            # security-relevant schema at previous head a6,
            # stamp it, then run the new migration through
            # real Alembic.
            connection = sqlite3.connect(database_path)
            connection.executescript(
                """
                PRAGMA foreign_keys = ON;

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

                CREATE TABLE email_verification_tokens (
                    id INTEGER NOT NULL PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    token_digest VARCHAR(64) NOT NULL,
                    created_at_ms FLOAT NOT NULL,
                    expires_at_ms FLOAT NOT NULL,
                    consumed_at_ms FLOAT,
                    CONSTRAINT
                        uq_email_verification_token_digest
                        UNIQUE (token_digest),
                    FOREIGN KEY(user_id)
                        REFERENCES users (id)
                        ON DELETE CASCADE
                );

                CREATE INDEX
                    ix_email_verification_tokens_id
                ON email_verification_tokens (id);

                CREATE INDEX
                    ix_email_verification_tokens_user_id
                ON email_verification_tokens (user_id);

                CREATE INDEX
                    ix_email_verification_tokens_token_digest
                ON email_verification_tokens (token_digest);

                CREATE TABLE alembic_version (
                    version_num VARCHAR(32)
                        NOT NULL PRIMARY KEY
                );

                INSERT INTO alembic_version (version_num)
                VALUES ('a6d4e91f2c70');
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
                    "original-password-hash",
                    1,
                    1_800_000_000_000.0,
                    "{}",
                ),
            )
            connection.commit()
            connection.close()

            # Upgrade the real previous schema to the new head.
            self.run_alembic(
                database_path,
                "b7c2d9e4a810",
            )

            connection = sqlite3.connect(database_path)

            revision = connection.execute(
                "SELECT version_num FROM alembic_version"
            ).fetchone()[0]
            self.assertEqual(
                revision,
                "b7c2d9e4a810",
            )

            columns = {
                row[1]: row
                for row in connection.execute(
                    "PRAGMA table_info("
                    "password_reset_tokens)"
                )
            }
            self.assertEqual(
                set(columns),
                {
                    "id",
                    "user_id",
                    "token_digest",
                    "created_at_ms",
                    "expires_at_ms",
                    "consumed_at_ms",
                },
            )
            self.assertEqual(
                columns["user_id"][3],
                1,
            )
            self.assertEqual(
                columns["token_digest"][3],
                1,
            )

            foreign_keys = list(
                connection.execute(
                    "PRAGMA foreign_key_list("
                    "password_reset_tokens)"
                )
            )
            self.assertTrue(
                any(
                    row[2] == "users"
                    and row[3] == "user_id"
                    and row[4] == "id"
                    and row[6].upper() == "CASCADE"
                    for row in foreign_keys
                )
            )

            indexes = {
                row[1]: row
                for row in connection.execute(
                    "PRAGMA index_list("
                    "password_reset_tokens)"
                )
            }
            self.assertIn(
                "ix_password_reset_tokens_user_id",
                indexes,
            )
            self.assertIn(
                "ix_password_reset_tokens_token_digest",
                indexes,
            )

            existing = connection.execute(
                """
                SELECT
                    email,
                    password,
                    email_verified,
                    email_verified_at_ms
                FROM users
                """
            ).fetchone()
            self.assertEqual(
                existing,
                (
                    "existing.patient@example.com",
                    "original-password-hash",
                    1,
                    1_800_000_000_000.0,
                ),
            )
            connection.close()

            # The password-reset schema is correct at b7. Upgrade the
            # same real database to the current authentication-session
            # head before exercising the current ORM and service.
            self.run_alembic(
                database_path,
                "c8e3f1a2b940",
            )

            connection = sqlite3.connect(database_path)
            current_revision = connection.execute(
                "SELECT version_num FROM alembic_version"
            ).fetchone()[0]
            self.assertEqual(
                current_revision,
                "c8e3f1a2b940",
            )

            user_columns = {
                row[1]: row
                for row in connection.execute(
                    "PRAGMA table_info(users)"
                )
            }
            self.assertIn(
                "auth_version",
                user_columns,
            )
            self.assertEqual(
                user_columns["auth_version"][3],
                1,
            )

            migrated_auth_version = connection.execute(
                "SELECT auth_version FROM users"
            ).fetchone()[0]
            self.assertEqual(
                migrated_auth_version,
                0,
            )
            connection.close()

            # Exercise the service against the fully migrated schema.
            engine = create_engine(
                f"sqlite:///{database_path}",
                connect_args={
                    "check_same_thread": False,
                },
            )
            Session = sessionmaker(bind=engine)
            now_ms = 1_900_000_000_000.0

            service = PasswordResetService(
                session_factory=Session,
                token_secret=TEST_SECRET,
                ttl_seconds=1800,
                clock_ms=lambda: now_ms,
            )

            issued = service.issue_for_email(
                " Existing.Patient@Example.com "
            )

            database = Session()
            record = database.query(
                PasswordResetToken
            ).one()
            self.assertNotEqual(
                record.token_digest,
                issued.token,
            )
            self.assertEqual(
                len(record.token_digest),
                64,
            )
            database.close()

            identity = service.reset_password(
                issued.token,
                password_hash_factory=lambda: (
                    "replacement-password-hash"
                ),
            )
            self.assertEqual(
                identity,
                "existing.patient@example.com",
            )

            database = Session()
            user = database.query(User).one()
            record = database.query(
                PasswordResetToken
            ).one()

            self.assertEqual(
                user.password,
                "replacement-password-hash",
            )
            self.assertEqual(
                user.auth_version,
                1,
            )
            self.assertEqual(
                record.consumed_at_ms,
                now_ms,
            )
            database.close()
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
