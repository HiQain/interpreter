"""Regression for Redis Lua fence ordering (Lua errors do not roll back XACK)."""
import re
import unittest
from interpreter.transports import redis_stream

class TestAckExpiryFenceOrder(unittest.TestCase):
    def test_fence_rejection_before_xack(self):
        script = redis_stream._ACK_JOURNALED_REFERENCE_SCRIPT
        fence = script.index("redis.call('EXISTS', ref .. ':expiry-fence')")
        ack = script.index("redis.call('XACK'")
        self.assertLess(fence, ack, 'fence must execute before XACK')
        self.assertIn('MEDUNO_CLINICAL_EXPIRY_FENCED', script)
        self.assertIn("redis.call('SET', ref .. ':acked'", script)
