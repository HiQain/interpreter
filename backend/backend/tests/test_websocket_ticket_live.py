from concurrent.futures import ThreadPoolExecutor
import os
import unittest
from uuid import uuid4

import redis

from gateway.websocket_ticket import (
    TICKET_KEY_PREFIX,
    WebSocketTicketInvalid,
    WebSocketTicketService,
)


REDIS_TEST_URL = os.environ.get(
    "MEDUNO_REDIS_TEST_URL",
    "",
)


@unittest.skipUnless(
    REDIS_TEST_URL,
    "MEDUNO_REDIS_TEST_URL is not configured",
)
class LiveWebSocketTicketTests(unittest.TestCase):
    def setUp(self):
        self.client = redis.Redis.from_url(
            REDIS_TEST_URL,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1,
        )
        self.client.ping()
        self.created_keys = set()
        self.secret = (
            "live-websocket-ticket-test-secret-"
            + uuid4().hex
        )
        self.service = WebSocketTicketService(
            client=self.client,
            key_secret=self.secret,
            ttl_seconds=30,
        )

    def tearDown(self):
        if self.created_keys:
            self.client.delete(*self.created_keys)
        self.client.close()

    def ticket_keys(self):
        return set(
            self.client.scan_iter(
                match=f"{TICKET_KEY_PREFIX}*"
            )
        )

    def test_real_redis_ticket_is_hashed_ttl_and_atomic(self):
        before = self.ticket_keys()

        ticket = self.service.issue(
            user_id=17,
            auth_version=4,
            purpose="signaling",
            consultation_id="consultation-live",
        )

        after_issue = self.ticket_keys()
        created = after_issue - before
        self.created_keys.update(created)

        self.assertEqual(len(created), 1)
        key = next(iter(created))
        stored = self.client.get(key)

        self.assertNotIn(ticket, key)
        self.assertNotIn(ticket, stored)
        self.assertTrue(key.startswith(TICKET_KEY_PREFIX))
        self.assertGreaterEqual(self.client.ttl(key), 1)
        self.assertLessEqual(self.client.ttl(key), 30)

        def consume_once(_):
            try:
                grant = self.service.consume(
                    ticket,
                    purpose="signaling",
                    consultation_id="consultation-live",
                )
                return (
                    "ok",
                    grant.user_id,
                    grant.auth_version,
                )
            except WebSocketTicketInvalid:
                return ("invalid",)

        with ThreadPoolExecutor(max_workers=12) as pool:
            outcomes = list(pool.map(consume_once, range(12)))

        successes = [
            outcome
            for outcome in outcomes
            if outcome[0] == "ok"
        ]
        rejected = [
            outcome
            for outcome in outcomes
            if outcome[0] == "invalid"
        ]

        self.assertEqual(successes, [("ok", 17, 4)])
        self.assertEqual(len(rejected), 11)
        self.assertFalse(self.client.exists(key))


if __name__ == "__main__":
    unittest.main()
