import importlib
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from gateway.models import SecurityAuditEvent


BACKEND = Path(__file__).resolve().parents[1]
ALEMBIC_CONFIG = BACKEND / "gateway/alembic.ini"


class SecurityAuditMigrationTests(unittest.TestCase):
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

    def test_revision_extends_auth_session_head(self):
        migration = importlib.import_module(
            "gateway.alembic.versions."
            "d9f4a2b7c610_add_security_audit_events"
        )

        self.assertEqual(
            migration.revision,
            "d9f4a2b7c610",
        )
        self.assertEqual(
            migration.down_revision,
            "c8e3f1a2b940",
        )

    def test_model_is_bounded_and_contains_no_raw_identity_fields(
        self,
    ):
        table = SecurityAuditEvent.__table__

        self.assertEqual(
            set(table.columns.keys()),
            {
                "id",
                "occurred_at_ms",
                "action",
                "outcome",
                "actor_digest",
                "resource_type",
                "resource_digest",
                "reason_code",
                "request_id",
                "network_digest",
            },
        )

        for forbidden in (
            "email",
            "ip",
            "token",
            "password",
            "consultation_id",
            "participant_id",
            "exception",
            "details",
        ):
            self.assertNotIn(
                forbidden,
                table.columns,
            )

        self.assertEqual(
            table.c.actor_digest.type.length,
            64,
        )
        self.assertEqual(
            table.c.resource_digest.type.length,
            64,
        )
        self.assertEqual(
            table.c.network_digest.type.length,
            64,
        )
        self.assertFalse(
            table.c.reason_code.nullable
        )

    def test_real_upgrade_creates_sanitized_append_only_schema(
        self,
    ):
        with tempfile.TemporaryDirectory(
            prefix="meduno-security-audit-migration-"
        ) as temporary:
            database_path = (
                Path(temporary) / "security-audit.db"
            )

            connection = sqlite3.connect(database_path)
            connection.executescript(
                """
                CREATE TABLE alembic_version (
                    version_num VARCHAR(32)
                        NOT NULL PRIMARY KEY
                );

                INSERT INTO alembic_version (version_num)
                VALUES ('c8e3f1a2b940');
                """
            )
            connection.commit()
            connection.close()

            self.run_alembic(
                database_path,
                "d9f4a2b7c610",
            )

            connection = sqlite3.connect(database_path)

            revision = connection.execute(
                "SELECT version_num FROM alembic_version"
            ).fetchone()[0]
            self.assertEqual(
                revision,
                "d9f4a2b7c610",
            )

            columns = {
                row[1]: row
                for row in connection.execute(
                    "PRAGMA table_info("
                    "security_audit_events)"
                )
            }

            self.assertEqual(
                set(columns),
                {
                    "id",
                    "occurred_at_ms",
                    "action",
                    "outcome",
                    "actor_digest",
                    "resource_type",
                    "resource_digest",
                    "reason_code",
                    "request_id",
                    "network_digest",
                },
            )

            for required in (
                "id",
                "occurred_at_ms",
                "action",
                "outcome",
                "resource_type",
                "reason_code",
            ):
                self.assertEqual(
                    columns[required][3],
                    1,
                )

            indexes = {
                row[1]
                for row in connection.execute(
                    "PRAGMA index_list("
                    "security_audit_events)"
                )
            }

            self.assertEqual(
                indexes,
                {
                    "ix_security_audit_events_id",
                    (
                        "ix_security_audit_events_"
                        "occurred_at_ms"
                    ),
                    "ix_security_audit_events_action",
                    "ix_security_audit_events_outcome",
                    (
                        "ix_security_audit_events_"
                        "actor_digest"
                    ),
                    (
                        "ix_security_audit_events_"
                        "resource_digest"
                    ),
                    (
                        "ix_security_audit_events_"
                        "request_id"
                    ),
                    (
                        "ix_security_audit_events_"
                        "network_digest"
                    ),
                },
            )

            connection.execute(
                """
                INSERT INTO security_audit_events (
                    occurred_at_ms,
                    action,
                    outcome,
                    actor_digest,
                    resource_type,
                    resource_digest,
                    reason_code,
                    request_id,
                    network_digest
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    1_800_000_000_000.0,
                    "authentication.login",
                    "denied",
                    "a" * 64,
                    "account",
                    "b" * 64,
                    "invalid_credentials",
                    "request-123",
                    "c" * 64,
                ),
            )
            connection.commit()

            stored = connection.execute(
                """
                SELECT
                    action,
                    outcome,
                    actor_digest,
                    resource_type,
                    reason_code
                FROM security_audit_events
                """
            ).fetchone()

            self.assertEqual(
                stored,
                (
                    "authentication.login",
                    "denied",
                    "a" * 64,
                    "account",
                    "invalid_credentials",
                ),
            )

            connection.close()


if __name__ == "__main__":
    unittest.main()
