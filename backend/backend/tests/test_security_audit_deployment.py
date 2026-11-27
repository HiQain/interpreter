from pathlib import Path
import unittest


BACKEND = Path(__file__).resolve().parents[1]
GENERAL_ENV = BACKEND / ".env.example"
RUNPOD_ENV = BACKEND / "deploy/runpod.env.example"
RUNPOD_GUIDE = BACKEND / "deploy/DEPLOY_RUNPOD.md"


class SecurityAuditDeploymentTests(unittest.TestCase):
    def test_environment_templates_expose_each_setting_once(self):
        general = GENERAL_ENV.read_text(encoding="utf-8")
        runpod = RUNPOD_ENV.read_text(encoding="utf-8")

        for content in (general, runpod):
            self.assertEqual(
                content.count("MEDUNO_AUDIT_SECRET="),
                1,
            )
            self.assertEqual(
                content.count("MEDUNO_AUDIT_RETENTION_DAYS=365"),
                1,
            )

        self.assertIn("independent random secret", general)
        self.assertIn("CHANGE: generate independently", runpod)

    def test_runpod_documents_private_durable_boundary(self):
        guide = RUNPOD_GUIDE.read_text(encoding="utf-8")

        required_contracts = (
            "domain-separated keyed\nHMAC digests",
            "do not include raw identifiers or free-text",
            "cannot fail the primary request",
            "Restrict direct access to the audit table",
            "defaults to 365",
            "30 through 2555 days",
        )

        for contract in required_contracts:
            with self.subTest(contract=contract):
                self.assertIn(" ".join(contract.split()), " ".join(guide.split()))

        lowered = guide.lower()
        for forbidden in (
            "store raw actor",
            "store raw network",
            "store raw resource",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, lowered)

    def test_runpod_documents_post_migration_cleanup(self):
        guide = RUNPOD_GUIDE.read_text(encoding="utf-8")

        migration = (
            "cd gateway && "
            "/workspace/venvs/meduno-interpreter/bin/python "
            "-m alembic upgrade head"
        )
        maintenance = (
            "/workspace/venvs/meduno-interpreter/bin/python "
            "-m gateway.security_audit_maintenance"
        )

        self.assertIn(migration, guide)
        self.assertIn(maintenance, guide)
        self.assertIn("Schedule this\ncommand daily", guide)
        self.assertLess(
            guide.index(migration),
            guide.index(maintenance),
        )
        self.assertIn(
            "strictly older than the\nconfigured retention boundary",
            guide,
        )


if __name__ == "__main__":
    unittest.main()
