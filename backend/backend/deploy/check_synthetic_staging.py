from __future__ import annotations

"""Fail-closed preflight for a single-pod, synthetic-only RunPod environment.

Validates configuration without printing secrets, contacting services or
reading environment files. Does NOT certify pod firewall/proxy boundaries,
licensing, or clinical safety. Use only for synthetic staging.
"""

import os
from urllib.parse import urlsplit


class StagingConfigurationError(ValueError):
    pass


def validate_synthetic_staging(env=None) -> tuple[str, ...]:
    env = os.environ if env is None else env
    problems = []

    def require(name, expected):
        if str(env.get(name, '')).strip().lower() != expected:
            problems.append(f'{name} must be {expected}')

    require('MEDUNO_ENV', 'production')
    require('MEDUNO_RETAIN_TRANSCRIPTS', '0')
    require('MEDUNO_CLINICAL_OUTBOX_ENABLED', 'false')
    require('MEDUNO_VOICE_STREAMING_ENABLED', '1')

    # Clinical reference processing must not be in use during synthetic staging.
    if str(env.get('MEDUNO_CLINICAL_REDIS_URL', '')).strip():
        problems.append('MEDUNO_CLINICAL_REDIS_URL must be empty')

    try:
        url = urlsplit(str(env.get('MEDUNO_REDIS_URL', '')).strip())
        if url.scheme not in ('redis', 'rediss') or url.hostname not in ('127.0.0.1', 'localhost', '::1'):
            problems.append('MEDUNO_REDIS_URL must be a loopback Redis URL')
        if not url.password or 'change' in url.password.lower():
            problems.append('MEDUNO_REDIS_URL must include a non-placeholder password')
    except ValueError:
        problems.append('MEDUNO_REDIS_URL must be a valid authenticated Redis URL')

    # This preflight is deliberately scoped to synthetic single-pod staging.
    # SQLite is allowed ONLY here; never use this as a clinical-pilot approval.
    if str(env.get('MEDUNO_ALLOW_SQLITE', '')).strip() == '1':
        if not str(env.get('MEDUNO_DATABASE_URL', '')).startswith('sqlite:'):
            problems.append('MEDUNO_ALLOW_SQLITE=1 requires sqlite: URL in synthetic staging')

    if str(env.get('FORWARDED_ALLOW_IPS', '')).strip() in ('', '*'):
        problems.append('FORWARDED_ALLOW_IPS must be a specific trusted proxy IP/CIDR')

    for name in ('MEDUNO_JWT_SECRET', 'MEDUNO_WS_TICKET_SECRET', 'MEDUNO_AUDIT_SECRET'):
        secret = str(env.get(name, ''))
        if len(secret) < 32 or 'change' in secret.lower():
            problems.append(f'{name} must be a non-placeholder secret of at least 32 characters')

    if problems:
        raise StagingConfigurationError('; '.join(problems))
    return ('Environment gate PASS (synthetic-only)',)


def main():
    try:
        for result in validate_synthetic_staging():
            print(result)
    except StagingConfigurationError as exc:
        print(f'Environment gate FAIL: {exc}')
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
