from shared.stream_client.redis_stream import RedisStreamClient
from shared.schemas.event_schema import AudioChunkEvent

client = RedisStreamClient(host="localhost", port=6379)

STREAM_NAME = "audio.in"
GROUP_NAME = "test-group"
CONSUMER_NAME = "consumer-1"

client.create_stream_if_not_exists(STREAM_NAME)

# 1️⃣ Publish event
event = AudioChunkEvent(
    session_id="sess_1",
    user_id="user_1",
    sequence=1,
    payload={"text": "hello world"},
)

event_id = client.publish_event(STREAM_NAME, event)
print("Published event:", event_id)

# 2️⃣ Read event
events = client.read_events(STREAM_NAME, GROUP_NAME, CONSUMER_NAME)

for message_id, data in events:
    print("Received:", message_id, data)

    # 3️⃣ Acknowledge
    client.ack_event(STREAM_NAME, GROUP_NAME, message_id)
    print("Acknowledged:", message_id)
