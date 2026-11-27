import redis
import json
import uuid
from typing import Dict, Any


class RedisStreamClient:
    def __init__(self, host="localhost", port=6379):
        self.redis = redis.Redis(host=host, port=port, decode_responses=True)

    def create_stream_if_not_exists(self, stream_name: str):
        try:
            self.redis.xgroup_create(stream_name, "init-group", id="0", mkstream=True)
        except redis.exceptions.ResponseError:
            # Group already exists
            pass

    def publish_event(self, stream_name: str, event):
        # Convert Pydantic model to dict
        event_data = event.model_dump()

        self.redis.xadd(stream_name, {"data": json.dumps(event_data)})

        return event_data["event_id"]


    def read_events(self, stream_name: str, group: str, consumer: str, count=10, block=5000):
        try:
            # Create group from beginning of stream
            self.redis.xgroup_create(stream_name, group, id="0", mkstream=True)
        except redis.exceptions.ResponseError:
            # Group already exists
            pass

        response = self.redis.xreadgroup(
            group,
            consumer,
            {stream_name: ">"},
            count=count,
            block=block,
        )

        events = []
        if response:
            for stream, messages in response:
                for message_id, message in messages:
                    data = json.loads(message["data"])
                    events.append((message_id, data))

        return events

    def ack_event(self, stream_name: str, group: str, message_id: str):
        self.redis.xack(stream_name, group, message_id)
