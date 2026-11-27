from __future__ import annotations

import unittest

from scripts.provision_consultation import main


class FakeProvisioner:
    def __init__(self, *, error=None):
        self.provisioned = []
        self.revoked = []
        self.trusted = []
        self.error = error

    async def provision(
        self,
        *,
        consultation_id,
        patient_email,
        doctor_email,
        **trusted,
    ):
        if self.error is not None:
            raise self.error
        self.provisioned.append(
            (consultation_id, patient_email, doctor_email)
        )
        self.trusted.append(trusted)
        return object()

    async def revoke(self, *, consultation_id):
        self.revoked.append(consultation_id)
        return True


class ProvisionCliTests(unittest.TestCase):
    def test_grants_access_to_a_consultation(self):
        provisioner = FakeProvisioner()

        code = main(
            [
                "--consultation", "consultation-1",
                "--patient", "Patient@Example.com",
                "--doctor", "doctor@example.com",
            ],
            provisioner=provisioner,
        )

        self.assertEqual(code, 0)
        self.assertEqual(
            provisioner.provisioned,
            [(
                "consultation-1",
                "Patient@Example.com",
                "doctor@example.com",
            )],
        )

    def test_grants_trusted_vocabulary(self):
        provisioner = FakeProvisioner()

        code = main(
            [
                "--consultation", "consultation-1",
                "--patient", "patient@example.com",
                "--doctor", "doctor@example.com",
                "--patient-spoken-name", "ur=شعیب احمد",
                "--doctor-spoken-name", "en=Doctor Smith",
                "--asr-term", "ur=بلڈ پریشر",
                "--asr-term", "ur=چکر",
                "--asr-term", "en=blood pressure",
            ],
            provisioner=provisioner,
        )

        self.assertEqual(code, 0)
        self.assertEqual(
            provisioner.trusted,
            [{
                "patient_spoken_names": {
                    "ur": "شعیب احمد",
                },
                "doctor_spoken_names": {
                    "en": "Doctor Smith",
                },
                "asr_vocabulary": {
                    "ur": ["بلڈ پریشر", "چکر"],
                    "en": ["blood pressure"],
                },
            }],
        )

    def test_revokes_access(self):
        provisioner = FakeProvisioner()

        code = main(
            ["--consultation", "consultation-1", "--revoke"],
            provisioner=provisioner,
        )

        self.assertEqual(code, 0)
        self.assertEqual(provisioner.revoked, ["consultation-1"])
        self.assertEqual(provisioner.provisioned, [])

    def test_provisioning_requires_both_participants(self):
        provisioner = FakeProvisioner()

        with self.assertRaises(SystemExit):
            main(
                ["--consultation", "consultation-1"],
                provisioner=provisioner,
            )

    def test_reports_a_failure_without_a_traceback(self):
        from gateway.consultation_access import (
            ConsultationAccessProvisioningError,
        )

        provisioner = FakeProvisioner(
            error=ConsultationAccessProvisioningError(
                "Consultation participant does not exist"
            )
        )

        code = main(
            [
                "--consultation", "consultation-1",
                "--patient", "p@example.com",
                "--doctor", "d@example.com",
            ],
            provisioner=provisioner,
        )

        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
