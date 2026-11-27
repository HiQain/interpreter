import redis

from .auth import SECRET_KEY
from .database import SessionLocal
from .settings import GATEWAY_SETTINGS
from .websocket_ticket import (
    WebSocketTicketAuthenticator,
    WebSocketTicketService,
    WebSocketTicketSettings,
)


WEBSOCKET_TICKET_SETTINGS = WebSocketTicketSettings.from_env(
    fallback_secret=SECRET_KEY,
)

websocket_ticket_client = redis.Redis.from_url(
    GATEWAY_SETTINGS.redis_url,
    decode_responses=True,
    socket_connect_timeout=1.0,
    socket_timeout=1.0,
    max_connections=20,
)

websocket_ticket_service = WebSocketTicketService(
    client=websocket_ticket_client,
    key_secret=WEBSOCKET_TICKET_SETTINGS.key_secret,
    ttl_seconds=WEBSOCKET_TICKET_SETTINGS.ttl_seconds,
)

websocket_ticket_authenticator = WebSocketTicketAuthenticator(
    service=websocket_ticket_service,
    session_factory=SessionLocal,
)
