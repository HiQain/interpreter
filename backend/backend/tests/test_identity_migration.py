from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import sqlalchemy as sa


MIGRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "gateway/alembic/versions"
    / "f4c8d2a91b60_canonicalize_email_identities.py"
)


def load_migration():
    spec = importlib.util.spec_from_file_location(
        "meduno_identity_migration",
        MIGRATION_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def create_legacy_schema(connection):
    connection.execute(sa.text(
        "CREATE TABLE users ("
        "id INTEGER PRIMARY KEY, "
        "email VARCHAR UNIQUE NOT NULL)"
    ))
    connection.execute(sa.text(
        "CREATE TABLE consultation_access ("
        "id INTEGER PRIMARY KEY, "
        "consultation_id VARCHAR UNIQUE NOT NULL, "
        "patient_email VARCHAR NOT NULL, "
        "doctor_email VARCHAR NOT NULL)"
    ))
    connection.execute(sa.text(
        "CREATE TABLE consultation_transcripts ("
        "id INTEGER PRIMARY KEY, "
        "speaker_id VARCHAR NOT NULL)"
    ))


class IdentityMigrationTests(unittest.TestCase):
    def setUp(self):
        self.engine = sa.create_engine("sqlite://")
        self.migration = load_migration()

    def tearDown(self):
        self.engine.dispose()

    def test_revision_extends_trusted_vocabulary_head(self):
        self.assertEqual(
            self.migration.revision,
            "f4c8d2a91b60",
        )
        self.assertEqual(
            self.migration.down_revision,
            "e8b4a1c7d390",
        )

    def test_canonicalizes_the_complete_identity_graph(self):
        with self.engine.begin() as connection:
            create_legacy_schema(connection)

            connection.execute(
                sa.text(
                    "INSERT INTO users (id, email) VALUES "
                    "(1, ' Patient@Example.COM '), "
                    "(2, 'ＤＯＣＴＯＲ＠ＥＸＡＭＰＬＥ．ＣＯＭ')"
                )
            )
            connection.execute(
                sa.text(
                    "INSERT INTO consultation_access "
                    "(id, consultation_id, patient_email, "
                    "doctor_email) VALUES "
                    "(1, 'consultation-1', "
                    "' PATIENT@example.com ', "
                    "'Doctor@Example.Com')"
                )
            )
            connection.execute(
                sa.text(
                    "INSERT INTO consultation_transcripts "
                    "(id, speaker_id) VALUES "
                    "(1, ' Doctor@Example.COM ')"
                )
            )

            with patch.object(
                self.migration.op,
                "get_bind",
                return_value=connection,
            ):
                self.migration.upgrade()

            users = connection.execute(
                sa.text(
                    "SELECT id, email FROM users ORDER BY id"
                )
            ).all()
            access = connection.execute(
                sa.text(
                    "SELECT patient_email, doctor_email "
                    "FROM consultation_access"
                )
            ).one()
            transcript = connection.execute(
                sa.text(
                    "SELECT speaker_id "
                    "FROM consultation_transcripts"
                )
            ).scalar_one()

            self.assertEqual(
                users,
                [
                    (1, "patient@example.com"),
                    (2, "doctor@example.com"),
                ],
            )
            self.assertEqual(
                access,
                (
                    "patient@example.com",
                    "doctor@example.com",
                ),
            )
            self.assertEqual(
                transcript,
                "doctor@example.com",
            )

    def test_collision_fails_before_any_write(self):
        with self.engine.begin() as connection:
            create_legacy_schema(connection)

            connection.execute(
                sa.text(
                    "INSERT INTO users (id, email) VALUES "
                    "(1, 'Alice@Example.com'), "
                    "(2, 'alice@example.COM')"
                )
            )

            before = connection.execute(
                sa.text(
                    "SELECT id, email FROM users ORDER BY id"
                )
            ).all()

            with patch.object(
                self.migration.op,
                "get_bind",
                return_value=connection,
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "collision",
                ):
                    self.migration.upgrade()

            after = connection.execute(
                sa.text(
                    "SELECT id, email FROM users ORDER BY id"
                )
            ).all()

            self.assertEqual(after, before)

    def test_role_collision_fails_before_any_write(self):
        with self.engine.begin() as connection:
            create_legacy_schema(connection)

            connection.execute(
                sa.text(
                    "INSERT INTO users (id, email) VALUES "
                    "(1, 'patient@example.com'), "
                    "(2, 'doctor@example.com')"
                )
            )
            connection.execute(
                sa.text(
                    "INSERT INTO consultation_access "
                    "(id, consultation_id, patient_email, "
                    "doctor_email) VALUES "
                    "(1, 'consultation-1', "
                    "'Same@Example.com', "
                    "'same@example.COM')"
                )
            )

            with patch.object(
                self.migration.op,
                "get_bind",
                return_value=connection,
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "both consultation roles",
                ):
                    self.migration.upgrade()

            users = connection.execute(
                sa.text(
                    "SELECT email FROM users ORDER BY id"
                )
            ).scalars().all()
            self.assertEqual(
                users,
                [
                    "patient@example.com",
                    "doctor@example.com",
                ],
            )

    def test_invalid_identity_fails_before_any_write(self):
        with self.engine.begin() as connection:
            create_legacy_schema(connection)

            connection.execute(
                sa.text(
                    "INSERT INTO users (id, email) VALUES "
                    "(1, 'valid@example.com'), "
                    "(2, 'bad@\u202eexample.com')"
                )
            )

            with patch.object(
                self.migration.op,
                "get_bind",
                return_value=connection,
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "invalid user identity",
                ):
                    self.migration.upgrade()

            emails = connection.execute(
                sa.text(
                    "SELECT email FROM users ORDER BY id"
                )
            ).scalars().all()
            self.assertEqual(
                emails,
                [
                    "valid@example.com",
                    "bad@\u202eexample.com",
                ],
            )


if __name__ == "__main__":
    unittest.main()
