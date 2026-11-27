"""Grants or revokes a consultation's participant access.

Both WebSockets refuse a participant who is not assigned to the
consultation, and there is deliberately no HTTP route to grant that: an
authenticated user could otherwise write themselves into any
consultation. Access is provisioned out of band, by this command or by
the appointment lifecycle.

    python -m scripts.provision_consultation \
        --consultation consultation-1 \
        --patient patient@example.com \
        --doctor doctor@example.com

Both accounts must already exist; sign them up first.
"""
from __future__ import annotations

import argparse
import asyncio
import sys


def _parse_language_assignments(
    values,
    *,
    multiple: bool,
):
    if not values:
        return None

    parsed = {}

    for raw in values:
        language, separator, value = str(raw).partition("=")
        language = language.strip()
        value = value.strip()

        if not separator or not language or not value:
            raise ValueError(
                "Vocabulary values must use LANGUAGE=VALUE"
            )

        if multiple:
            parsed.setdefault(language, []).append(value)
        else:
            if language in parsed:
                raise ValueError(
                    f"Duplicate spoken name language: {language}"
                )
            parsed[language] = value

    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Grant or revoke consultation access for a "
            "patient and doctor"
        )
    )
    parser.add_argument(
        "--consultation",
        required=True,
        help="Consultation (room) id used by both clients",
    )
    parser.add_argument(
        "--patient",
        help="Email of the patient account",
    )
    parser.add_argument(
        "--doctor",
        help="Email of the doctor account",
    )
    parser.add_argument(
        "--patient-spoken-name",
        action="append",
        default=[],
        metavar="LANGUAGE=NAME",
        help=(
            "Explicit consented patient pronunciation hint; "
            "repeat for multiple languages"
        ),
    )
    parser.add_argument(
        "--doctor-spoken-name",
        action="append",
        default=[],
        metavar="LANGUAGE=NAME",
        help=(
            "Explicit consented doctor pronunciation hint; "
            "repeat for multiple languages"
        ),
    )
    parser.add_argument(
        "--asr-term",
        action="append",
        default=[],
        metavar="LANGUAGE=TERM",
        help=(
            "Approved consultation vocabulary term; "
            "repeat for multiple terms"
        ),
    )
    parser.add_argument(
        "--revoke",
        action="store_true",
        help="Remove access instead of granting it",
    )
    return parser


def main(argv=None, *, provisioner=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if provisioner is None:
        from gateway.consultation_access import (
            ConsultationAccessProvisioner,
        )

        provisioner = ConsultationAccessProvisioner()

    from gateway.consultation_access import (
        ConsultationAccessProvisioningError,
    )

    try:
        if args.revoke:
            removed = asyncio.run(
                provisioner.revoke(
                    consultation_id=args.consultation,
                )
            )
            print(
                f"Revoked access to {args.consultation}"
                if removed
                else f"No access recorded for {args.consultation}"
            )
            return 0

        if not args.patient or not args.doctor:
            parser.error(
                "--patient and --doctor are required "
                "unless --revoke is given"
            )

        try:
            patient_spoken_names = (
                _parse_language_assignments(
                    args.patient_spoken_name,
                    multiple=False,
                )
            )
            doctor_spoken_names = (
                _parse_language_assignments(
                    args.doctor_spoken_name,
                    multiple=False,
                )
            )
            asr_vocabulary = _parse_language_assignments(
                args.asr_term,
                multiple=True,
            )
        except ValueError as error:
            parser.error(str(error))

        provision_options = {
            "consultation_id": args.consultation,
            "patient_email": args.patient,
            "doctor_email": args.doctor,
        }
        if patient_spoken_names is not None:
            provision_options["patient_spoken_names"] = (
                patient_spoken_names
            )
        if doctor_spoken_names is not None:
            provision_options["doctor_spoken_names"] = (
                doctor_spoken_names
            )
        if asr_vocabulary is not None:
            provision_options["asr_vocabulary"] = (
                asr_vocabulary
            )

        asyncio.run(
            provisioner.provision(**provision_options)
        )
        print(
            f"Granted {args.patient} (patient) and "
            f"{args.doctor} (doctor) access to "
            f"{args.consultation}"
        )
        return 0

    except ConsultationAccessProvisioningError as error:
        print(f"Could not provision access: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
