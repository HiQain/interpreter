from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import unittest
from uuid import uuid4

import redis

from gateway.rate_limit import (
    RateLimitRule,
    RedisRateLimiter,
)


REDIS_TEST_URL = os.environ.get(
    "MEDUNO_REDIS_TEST_URL",
    "",
)


@unittest.skipUnless(
    REDIS_TEST_URL,
    "MEDUNO_REDIS_TEST_URL is not configured",
)
class LiveRedisRateLimitTests(unittest.TestCase):
    def setUp(self):
        self.client = redis.Redis.from_url(
            REDIS_TEST_URL,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1,
        )
        self.client.ping()
        self.namespace = (
            f"meduno:test:auth-limit:{uuid4().hex}"
        )
        self.limiter = RedisRateLimiter(
            client=self.client,
            key_secret="CI-only rate-limit test secret",
            namespace=self.namespace,
        )

    def tearDown(self):
        keys = list(
            self.client.scan_iter(
                match=f"{self.namespace}:*"
            )
        )
        if keys:
            self.client.delete(*keys)


    def test_resend_cooldown_and_daily_caps_use_real_lua(self):
        identity = "patient.resend@example.com"
        network = "198.51.100.91"
        rules = (
            RateLimitRule(
                dimension="identity_cooldown",
                subject=identity,
                limit=1,
                window_seconds=60,
            ),
            RateLimitRule(
                dimension="identity_daily",
                subject=identity,
                limit=3,
                window_seconds=120,
            ),
            RateLimitRule(
                dimension="network_daily",
                subject=network,
                limit=10,
                window_seconds=120,
            ),
        )

        first = self.limiter.check(
            action="verification_resend",
            rules=rules,
        )
        second = self.limiter.check(
            action="verification_resend",
            rules=rules,
        )

        self.assertTrue(first.allowed)
        self.assertFalse(second.allowed)
        self.assertGreaterEqual(
            second.retry_after_seconds,
            1,
        )
        self.assertLessEqual(
            second.retry_after_seconds,
            60,
        )

        cooldown_key = self.limiter._key(
            action="verification_resend",
            rule=rules[0],
        )
        identity_daily_key = self.limiter._key(
            action="verification_resend",
            rule=rules[1],
        )
        network_daily_key = self.limiter._key(
            action="verification_resend",
            rule=rules[2],
        )

        # Simulate cooldown expiry without sleeping. The daily counters
        # remain intact and continue limiting the same identity.
        self.client.delete(cooldown_key)
        third = self.limiter.check(
            action="verification_resend",
            rules=rules,
        )
        self.assertTrue(third.allowed)

        self.client.delete(cooldown_key)
        fourth = self.limiter.check(
            action="verification_resend",
            rules=rules,
        )
        self.assertFalse(fourth.allowed)
        self.assertGreaterEqual(
            fourth.retry_after_seconds,
            1,
        )
        self.assertLessEqual(
            fourth.retry_after_seconds,
            120,
        )

        self.assertEqual(
            int(self.client.get(identity_daily_key)),
            4,
        )
        self.assertEqual(
            int(self.client.get(network_daily_key)),
            4,
        )

        keys = list(
            self.client.scan_iter(
                match=f"{self.namespace}:*"
            )
        )
        joined = " ".join(keys)
        self.assertNotIn(identity, joined)
        self.assertNotIn(network, joined)

    def test_concurrent_limit_ttl_and_hashed_keys(self):
        identity = "patient.concurrent@example.com"
        network = "198.51.100.80"
        rules = (
            RateLimitRule(
                dimension="identity_network",
                subject=f"{identity}\x00{network}",
                limit=5,
                window_seconds=60,
            ),
            RateLimitRule(
                dimension="network",
                subject=network,
                limit=100,
                window_seconds=60,
            ),
        )

        def attempt(_):
            return self.limiter.check(
                action="login",
                rules=rules,
            )

        with ThreadPoolExecutor(max_workers=20) as executor:
            decisions = list(
                executor.map(attempt, range(20))
            )

        self.assertEqual(
            sum(
                1 for decision in decisions
                if decision.allowed
            ),
            5,
        )
        self.assertEqual(
            sum(
                1 for decision in decisions
                if not decision.allowed
            ),
            15,
        )

        keys = sorted(
            self.client.scan_iter(
                match=f"{self.namespace}:*"
            )
        )
        self.assertEqual(len(keys), 2)

        joined = " ".join(keys)
        self.assertNotIn(identity, joined)
        self.assertNotIn(network, joined)

        self.assertEqual(
            sorted(int(self.client.get(key)) for key in keys),
            [20, 20],
        )
        self.assertTrue(
            all(
                1 <= self.client.ttl(key) <= 60
                for key in keys
            )
        )


if __name__ == "__main__":
    unittest.main()
