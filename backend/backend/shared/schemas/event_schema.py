from pydantic import BaseModel, Field
from typing import Dict, Any, Optional
from uuid import uuid4
import time


class BaseEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    session_id: str
    user_id: str
    sequence: int
    timestamp: float = Field(default_factory=lambda: time.time())
    type: str
    payload: Dict[str, Any]
    meta: Optional[Dict[str, Any]] = None


class AudioChunkEvent(BaseEvent):
    type: str = "audio_chunk"


class TranscriptEvent(BaseEvent):
    type: str = "transcript"


class TranslationEvent(BaseEvent):
    type: str = "translation"


class TTSAudioEvent(BaseEvent):
    type: str = "tts_audio"


class TTSEvent(BaseEvent):

    def __init__(self, session_id, user_id, sequence, payload, meta=None):
        super().__init__(
            session_id=session_id,
            user_id=user_id,
            sequence=sequence,
            type="tts",
            payload=payload,
            meta=meta
        )
