from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from alembic.migration import MigrationContext
from alembic.operations import Operations
import sqlalchemy as sa


MIGRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "gateway/alembic/versions"
    / "a6d4e91f2c70_add_email_verification.py"
)


def load_migration():
    spec = importlib.util.spec_from_file_location(
        "meduno_email_verification_migration",
        MIGRATION_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class EmailVerificationMigrationTests(unittest.TestCase):
    def setUp(self):
        self.engine = sa.create_engine("sqlite://")
        self.migration = load_migration()

    def tearDown(self):
        self.engine.dispose()

    def test_revision_extends_identity_canonicalization_head(self):
        self.assertEqual(
            self.migration.revision,
            "a6d4e91f2c70",
        )
        self.assertEqual(
            self.migration.down_revision,
            "f4c8d2a91b60",
        )

    def test_upgrade_preserves_users_and_adds_secure_token_schema(
        self,
    ):
        with self.engine.begin() as connection:
            connection.execute(sa.text(
                "CREATE TABLE users ("
                "id INTEGER PRIMARY KEY, "
                "email VARCHAR UNIQUE NOT NULL)"
            ))
            connection.execute(
                sa.text(
                    "INSERT INTO users (id, email) "
                    "VALUES (1, 'existing@example.com')"
                )
            )

            context = MigrationContext.configure(connection)
            operations = Operations(context)

            with patch.object(
                self.migration,
                "op",
                operations,
            ):
                self.migration.upgrade()

            user = connection.execute(
                sa.text(
                    "SELECT email, email_verified, "
                    "email_verified_at_ms "
                    "FROM users WHERE id = 1"
                )
            ).one()

            self.assertEqual(
                user,
                ("existing@example.com", 0, None),
            )

            inspector = sa.inspect(connection)
            self.assertIn(
                "email_verification_tokens",
                inspector.get_table_names(),
            )

            user_columns = {
                column["name"]
                for column in inspector.get_columns("users")
            }
            self.assertIn(
                "email_verified",
                user_columns,
            )
            self.assertIn(
                "email_verified_at_ms",
                user_columns,
            )

            token_columns = {
                column["name"]
                for column in inspector.get_columns(
                    "email_verification_tokens"
                )
            }
            self.assertEqual(
                token_columns,
                {
                    "id",
                    "user_id",
                    "token_digest",
                    "created_at_ms",
                    "expires_at_ms",
                    "consumed_at_ms",
                },
            )

            foreign_keys = inspector.get_foreign_keys(
                "email_verification_tokens"
            )
            self.assertEqual(len(foreign_keys), 1)
            self.assertEqual(
                foreign_keys[0]["referred_table"],
                "users",
            )
            self.assertEqual(
                foreign_keys[0]["constrained_columns"],
                ["user_id"],
            )
            self.assertEqual(
                foreign_keys[0]["referred_columns"],
                ["id"],
            )
            self.assertEqual(
                foreign_keys[0]["options"].get("ondelete"),
                "CASCADE",
            )

            unique_constraints = (
                inspector.get_unique_constraints(
                    "email_verification_tokens"
                )
            )
            self.assertTrue(any(
                constraint["column_names"]
                == ["token_digest"]
                for constraint in unique_constraints
            ))

            index_columns = {
                tuple(index["column_names"])
                for index in inspector.get_indexes(
                    "email_verification_tokens"
                )
            }
            self.assertIn(("user_id",), index_columns)
            self.assertIn(("token_digest",), index_columns)

    def test_existing_users_are_not_silently_verified(self):
        with self.engine.begin() as connection:
            connection.execute(sa.text(
                "CREATE TABLE users ("
                "id INTEGER PRIMARY KEY, "
                "email VARCHAR UNIQUE NOT NULL)"
            ))
            connection.execute(sa.text(
                "INSERT INTO users (id, email) VALUES "
                "(1, 'patient@example.com'), "
                "(2, 'doctor@example.com')"
            ))

            context = MigrationContext.configure(connection)
            operations = Operations(context)

            with patch.object(
                self.migration,
                "op",
                operations,
            ):
                self.migration.upgrade()

            verification_states = connection.execute(
                sa.text(
                    "SELECT email, email_verified "
                    "FROM users ORDER BY id"
                )
            ).all()

            self.assertEqual(
                verification_states,
                [
                    ("patient@example.com", 0),
                    ("doctor@example.com", 0),
                ],
            )


if __name__ == "__main__":
    unittest.main()
