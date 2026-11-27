"""Operator command for bounded security-audit retention."""

from .security_audit import SecurityAuditMaintenanceError
from .security_audit_runtime import (
    SECURITY_AUDIT_SETTINGS,
    security_audit_log,
)


def main() -> int:
    try:
        deleted = security_audit_log.purge_expired(
            retention_days=(
                SECURITY_AUDIT_SETTINGS.retention_days
            ),
        )
    except SecurityAuditMaintenanceError:
        print(
            "Security audit retention cleanup failed"
        )
        return 1

    print(
        "Security audit retention cleanup complete: "
        f"{deleted} event(s) removed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
