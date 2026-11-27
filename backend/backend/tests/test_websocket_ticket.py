import unittest

from gateway.websocket_ticket import (
    TICKET_KEY_PREFIX,
    WebSocketTicketAuthenticator,
    WebSocketTicketInvalid,
    WebSocketTicketService,
    WebSocketTicketSettings,
    WebSocketTicketUnavailable,
)


SECRET = (
    "websocket-ticket-test-secret-"
    "with-more-than-thirty-two-bytes"
)


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.set_calls = []
        self.getdel_calls = []
        self.fail_set = False
        self.fail_getdel = False

    def set(self, key, value, *, ex, nx):
        if self.fail_set:
            raise RuntimeError("redis host password=secret")

        self.set_calls.append({
            "key": key,
            "value": value,
            "ex": ex,
            "nx": nx,
        })

        if nx and key in self.values:
            return False

        self.values[key] = value
        return True

    def getdel(self, key):
        if self.fail_getdel:
            raise RuntimeError("redis host password=secret")

        self.getdel_calls.append(key)
        return self.values.pop(key, None)


class WebSocketTicketSettingsTests(unittest.TestCase):
    def test_development_derives_separate_stable_secret(self):
        jwt_secret = (
            "development-jwt-secret-"
            "with-more-than-thirty-two-bytes"
        )

        first = WebSocketTicketSettings.from_env(
            {},
            fallback_secret=jwt_secret,
        )
        second = WebSocketTicketSettings.from_env(
            {},
            fallback_secret=jwt_secret,
        )

        self.assertEqual(first.environment, "development")
        self.assertEqual(first.ttl_seconds, 30)
        self.assertEqual(first.key_secret, second.key_secret)
        self.assertNotEqual(first.key_secret, jwt_secret)
        self.assertGreaterEqual(
            len(first.key_secret.encode("utf-8")),
            32,
        )

    def test_production_requires_independent_secret(self):
        jwt_secret = (
            "production-jwt-secret-"
            "with-more-than-thirty-two-bytes"
        )

        with self.assertRaises(ValueError):
            WebSocketTicketSettings.from_env(
                {"MEDUNO_ENV": "production"},
                fallback_secret=jwt_secret,
            )

        with self.assertRaises(ValueError):
            WebSocketTicketSettings.from_env(
                {
                    "MEDUNO_ENV": "production",
                    "MEDUNO_WS_TICKET_SECRET": jwt_secret,
                },
                fallback_secret=jwt_secret,
            )

        settings = WebSocketTicketSettings.from_env(
            {
                "MEDUNO_ENV": "production",
                "MEDUNO_WS_TICKET_SECRET": (
                    "independent-websocket-ticket-secret-"
                    "with-more-than-thirty-two-bytes"
                ),
                "MEDUNO_WS_TICKET_TTL_SECONDS": "20",
            },
            fallback_secret=jwt_secret,
        )

        self.assertEqual(settings.ttl_seconds, 20)
        self.assertNotEqual(settings.key_secret, jwt_secret)

    def test_invalid_secret_and_ttl_are_rejected(self):
        fallback = (
            "development-fallback-secret-"
            "with-more-than-thirty-two-bytes"
        )

        for value in ("", "short"):
            with self.subTest(secret=value):
                with self.assertRaises(ValueError):
                    WebSocketTicketSettings.from_env(
                        {
                            "MEDUNO_ENV": "production",
                            "MEDUNO_WS_TICKET_SECRET": value,
                        },
                        fallback_secret=fallback,
                    )

        for ttl in ("not-an-int", "4", "61"):
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    WebSocketTicketSettings.from_env(
                        {
                            "MEDUNO_WS_TICKET_TTL_SECONDS": ttl,
                        },
                        fallback_secret=fallback,
                    )


class FakeUser:
    def __init__(
        self,
        *,
        user_id=17,
        email="doctor@example.com",
        auth_version=4,
        verified=True,
    ):
        self.id = user_id
        self.email = email
        self.auth_version = auth_version
        self.email_verified = verified


class FakeUserQuery:
    def __init__(self, user):
        self.user = user

    def filter(self, expression):
        return self

    def first(self):
        return self.user


class FakeUserDatabase:
    def __init__(self, user):
        self.user = user
        self.closed = False

    def query(self, model):
        return FakeUserQuery(self.user)

    def close(self):
        self.closed = True


class WebSocketTicketAuthenticatorTests(
    unittest.IsolatedAsyncioTestCase
):
    def setUp(self):
        self.redis = FakeRedis()
        self.service = WebSocketTicketService(
            client=self.redis,
            key_secret=SECRET,
            ttl_seconds=30,
        )
        self.user = FakeUser()
        self.databases = []

        def session_factory():
            database = FakeUserDatabase(self.user)
            self.databases.append(database)
            return database

        self.authenticator = WebSocketTicketAuthenticator(
            service=self.service,
            session_factory=session_factory,
        )

    def issue(self):
        return self.service.issue(
            user_id=17,
            auth_version=4,
            purpose="signaling",
            consultation_id="consultation-1",
        )

    async def test_current_verified_account_is_resolved(self):
        identity = await self.authenticator.authenticate(
            self.issue(),
            purpose="signaling",
            consultation_id="consultation-1",
        )

        self.assertEqual(identity, "doctor@example.com")
        self.assertTrue(self.databases[0].closed)

        session = await self.authenticator.authenticate_session(
            self.issue(),
            purpose="signaling",
            consultation_id="consultation-1",
        )
        self.assertEqual(
            session.identity,
            "doctor@example.com",
        )
        self.assertEqual(session.user_id, 17)
        self.assertEqual(session.auth_version, 4)
        self.assertTrue(self.databases[1].closed)

    async def test_logout_reset_and_lost_verification_reject_ticket(
        self,
    ):
        cases = (
            FakeUser(auth_version=5),
            FakeUser(verified=False),
            None,
        )

        for user in cases:
            with self.subTest(user=user):
                self.user = user
                with self.assertRaises(
                    WebSocketTicketInvalid
                ):
                    await self.authenticator.authenticate(
                        self.issue(),
                        purpose="signaling",
                        consultation_id="consultation-1",
                    )

    async def test_wrong_binding_rejects_before_account_use(self):
        with self.assertRaises(WebSocketTicketInvalid):
            await self.authenticator.authenticate(
                self.issue(),
                purpose="signaling",
                consultation_id="consultation-2",
            )

        self.assertEqual(self.databases, [])


class WebSocketTicketServiceTests(unittest.TestCase):
    def setUp(self):
        self.redis = FakeRedis()
        self.service = WebSocketTicketService(
            client=self.redis,
            key_secret=SECRET,
            ttl_seconds=30,
        )

    def issue_signaling(self):
        return self.service.issue(
            user_id=17,
            auth_version=4,
            purpose="signaling",
            consultation_id="consultation-1",
        )

    def test_issue_stores_digest_not_raw_ticket(self):
        ticket = self.issue_signaling()

        self.assertTrue(ticket)
        self.assertEqual(len(self.redis.set_calls), 1)

        call = self.redis.set_calls[0]
        self.assertTrue(
            call["key"].startswith(TICKET_KEY_PREFIX)
        )
        self.assertNotIn(ticket, call["key"])
        self.assertNotIn(ticket, call["value"])
        self.assertEqual(call["ex"], 30)
        self.assertIs(call["nx"], True)

    def test_ticket_is_single_use_and_returns_bound_grant(self):
        ticket = self.issue_signaling()

        grant = self.service.consume(
            ticket,
            purpose="signaling",
            consultation_id="consultation-1",
        )

        self.assertEqual(grant.user_id, 17)
        self.assertEqual(grant.auth_version, 4)
        self.assertEqual(grant.purpose, "signaling")
        self.assertEqual(
            grant.consultation_id,
            "consultation-1",
        )

        with self.assertRaises(WebSocketTicketInvalid):
            self.service.consume(
                ticket,
                purpose="signaling",
                consultation_id="consultation-1",
            )

    def test_ticket_is_bound_to_purpose_room_role_and_language(self):
        signaling = self.issue_signaling()

        with self.assertRaises(WebSocketTicketInvalid):
            self.service.consume(
                signaling,
                purpose="signaling",
                consultation_id="consultation-2",
            )

        interpreter = self.service.issue(
            user_id=18,
            auth_version=2,
            purpose="interpreter",
            consultation_id="consultation-3",
            role="doctor",
            language="EN",
        )

        with self.assertRaises(WebSocketTicketInvalid):
            self.service.consume(
                interpreter,
                purpose="interpreter",
                consultation_id="consultation-3",
                role="patient",
                language="en",
            )

        # A binding failure burns the credential and prevents replay.
        with self.assertRaises(WebSocketTicketInvalid):
            self.service.consume(
                interpreter,
                purpose="interpreter",
                consultation_id="consultation-3",
                role="doctor",
                language="en",
            )

    def test_invalid_and_missing_tickets_are_rejected(self):
        for ticket in (None, "", "   ", "unknown-ticket"):
            with self.subTest(ticket=ticket):
                with self.assertRaises(
                    WebSocketTicketInvalid
                ):
                    self.service.consume(
                        ticket,
                        purpose="signaling",
                        consultation_id="consultation-1",
                    )

    def test_configuration_and_grants_are_strict(self):
        for secret in ("", "short-secret"):
            with self.assertRaises(ValueError):
                WebSocketTicketService(
                    client=self.redis,
                    key_secret=secret,
                )

        for ttl in (True, 0, 4, 61, "30"):
            with self.assertRaises(ValueError):
                WebSocketTicketService(
                    client=self.redis,
                    key_secret=SECRET,
                    ttl_seconds=ttl,
                )

        with self.assertRaises(ValueError):
            self.service.issue(
                user_id=0,
                auth_version=0,
                purpose="signaling",
                consultation_id="consultation-1",
            )

        with self.assertRaises(ValueError):
            self.service.issue(
                user_id=1,
                auth_version=-1,
                purpose="signaling",
                consultation_id="consultation-1",
            )

        with self.assertRaises(ValueError):
            self.service.issue(
                user_id=1,
                auth_version=0,
                purpose="interpreter",
                consultation_id="consultation-1",
                role="admin",
                language="en",
            )

    def test_redis_failures_are_sanitized_and_fail_closed(self):
        self.redis.fail_set = True

        with self.assertRaises(
            WebSocketTicketUnavailable
        ) as issued:
            self.issue_signaling()

        self.assertNotIn(
            "password",
            str(issued.exception).lower(),
        )

        self.redis.fail_set = False
        ticket = self.issue_signaling()
        self.redis.fail_getdel = True

        with self.assertRaises(
            WebSocketTicketUnavailable
        ) as consumed:
            self.service.consume(
                ticket,
                purpose="signaling",
                consultation_id="consultation-1",
            )

        self.assertNotIn(
            "password",
            str(consumed.exception).lower(),
        )


if __name__ == "__main__":
    unittest.main()
