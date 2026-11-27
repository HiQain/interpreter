from __future__ import annotations

import pytest
from deploy.check_synthetic_staging import (
    StagingConfigurationError, validate_synthetic_staging,
)


def safe_env():
    return {
        'MEDUNO_ENV': 'production',
        'MEDUNO_RETAIN_TRANSCRIPTS': '0',
        'MEDUNO_CLINICAL_OUTBOX_ENABLED': 'false',
        'MEDUNO_VOICE_STREAMING_ENABLED': '1',
        'MEDUNO_CLINICAL_REDIS_URL': '',
        'MEDUNO_REDIS_URL': 'redis://:safeexamplepass@127.0.0.1:6379/0',
        'MEDUNO_ALLOW_SQLITE': '1',
        'MEDUNO_DATABASE_URL': 'sqlite:////tmp/synthetic-only.db',
        'FORWARDED_ALLOW_IPS': '10.0.0.3',
        'MEDUNO_JWT_SECRET': 'a' * 48,
        'MEDUNO_WS_TICKET_SECRET': 'b' * 48,
        'MEDUNO_AUDIT_SECRET': 'c' * 48,
    }


def test_valid_synthetic_environment():
    assert validate_synthetic_staging(safe_env())


@pytest.mark.parametrize('key,value', [
    ('MEDUNO_ENV', 'development'),
    ('MEDUNO_RETAIN_TRANSCRIPTS', '1'),
    ('MEDUNO_CLINICAL_OUTBOX_ENABLED', 'true'),
    ('MEDUNO_CLINICAL_REDIS_URL', 'redis://127.0.0.1:6380/0'),
    ('MEDUNO_REDIS_URL', 'redis://127.0.0.1:6379/0'),
    ('MEDUNO_REDIS_URL', 'redis://:password@192.0.2.3:6379/0'),
    ('FORWARDED_ALLOW_IPS', '*'),
    ('MEDUNO_VOICE_STREAMING_ENABLED', '0'),
    ('MEDUNO_JWT_SECRET', 'short'),
])
def test_unsafe_environment_rejected(key, value):
    env = safe_env()
    env[key] = value
    with pytest.raises(StagingConfigurationError):
        validate_synthetic_staging(env)


def test_missing_configuration_rejected():
    with pytest.raises(StagingConfigurationError):
        validate_synthetic_staging({})
