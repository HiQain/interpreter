import redis
import json
import uuid
from typing import Dict, Optional

from shared.stream_client.redis_stream import RedisStreamClient
from shared.schemas.event_schema import BaseEvent


class SessionManager:

    def __init__(self, host="localhost", port=6379):
        self.redis = redis.Redis(host=host, port=port, decode_responses=True)
        self.stream_client = RedisStreamClient(host=host, port=port)
        self.session_stream = "session.events"

    def _session_key(self, session_id: str) -> str:
        return f"session:{session_id}"

    def create_session(self, user_a: str, user_b: str, source_lang: str, target_lang: str) -> Dict:
        session_id = str(uuid.uuid4())

        session_data = {
            "session_id": session_id,
            "participants": [user_a, user_b],
            "source_lang": source_lang,
            "target_lang": target_lang,
            "state": "active",
            "last_sequence": {}
        }

        self.redis.set(self._session_key(session_id), json.dumps(session_data))

        # Emit session_created event
        event = BaseEvent(
            session_id=session_id,
            user_id=user_a,
            sequence=0,
            type="session_created",
            payload=session_data
        )

        self.stream_client.publish_event(self.session_stream, event)

        return session_data

    def get_session(self, session_id: str) -> Optional[Dict]:
        data = self.redis.get(self._session_key(session_id))
        if data:
            return json.loads(data)
        return None

    def update_session(self, session_id: str, updates: Dict) -> Optional[Dict]:
        session = self.get_session(session_id)
        if not session:
            return None

        session.update(updates)
        self.redis.set(self._session_key(session_id), json.dumps(session))

        # Emit session_updated event
        event = BaseEvent(
            session_id=session_id,
            user_id=session["participants"][0],
            sequence=0,
            type="session_updated",
            payload=updates
        )

        self.stream_client.publish_event(self.session_stream, event)

        return session
