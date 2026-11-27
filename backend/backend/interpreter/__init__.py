"""Core contracts and configuration for the MEDUNO interpreter."""

from .cancellation import (
    CancellationRegistry,
    CancellationToken,
    PipelineCancelled,
    PipelineKey,
)
from .config import InterpreterSettings
from .router import ModelRouter, RouteFailed
from .telemetry import (
    ConsentRequired,
    InMemoryMetricsSink,
    LearningConsent,
    LearningEventFactory,
    MetricsSink,
    PipelineMetric,
    PrivacyPolicy,
    TelemetryRecorder,
)
from .worker import (
    ReliableEventWorker,
    WorkerBatchResult,
)
from .transports import (
    RedisStreamTransport,
    TransportConfigurationError,
)
from .runtime import (
    InterpreterRuntime,
    RuntimeOptions,
    build_runtime,
)
from .segmentation import (
    AdaptiveEnergySegmenter,
    SegmentationConfig,
    SegmentationKey,
    SegmentEndReason,
    UtteranceSegment,
)
from .session import (
    InterpreterSession,
    Participant,
    ParticipantNotFound,
    ParticipantRole,
    SessionError,
    SessionNotActive,
    SessionNotFound,
    SessionRegistry,
    SessionState,
)
from .events import (
    EventDelivery,
    EventTransport,
    EventType,
    InterpreterEvent,
    StreamName,
)
from .factory import (
    ProviderCatalog,
    RuntimeConfigurationError,
    api_keys_from_env,
    build_pipeline,
)
from .pipeline import PipelineCoordinator, PipelineResult
from .ingress import (
    AudioIngressController,
    IngressResult,
)
from .handlers import (
    InvalidAudioEvent,
    PipelineEventHandler,
)
from .orchestrator import (
    DeliveryEnvelope,
    InterpreterOrchestrator,
)
from .contracts import (
    AudioRequest,
    EngineHealth,
    EngineMode,
    EngineResult,
    SpeechResult,
    TextRequest,
    TranslationResult,
    VoiceResult,
)

__all__ = [
    "AudioRequest",
    "CancellationRegistry",
    "CancellationToken",
    "EngineHealth",
    "EngineMode",
    "EngineResult",
    "InterpreterSettings",
    "ModelRouter",
    "PipelineCancelled",
    "PipelineKey",
    "RouteFailed",
    "SpeechResult",
    "TextRequest",
    "TranslationResult",
    "PipelineCoordinator",
    "PipelineResult",
    "ProviderCatalog",
    "RuntimeConfigurationError",
    "api_keys_from_env",
    "build_pipeline",
    "InterpreterSession",
    "Participant",
    "ParticipantNotFound",
    "ParticipantRole",
    "SessionError",
    "SessionNotActive",
    "SessionNotFound",
    "SessionRegistry",
    "SessionState",
    "DeliveryEnvelope",
    "InterpreterOrchestrator",
    "EventDelivery",
    "EventTransport",
    "EventType",
    "InterpreterEvent",
    "StreamName",
    "RedisStreamTransport",
    "TransportConfigurationError",
    "ReliableEventWorker",
    "WorkerBatchResult",
    "InvalidAudioEvent",
    "PipelineEventHandler",
    "AdaptiveEnergySegmenter",
    "SegmentationConfig",
    "SegmentationKey",
    "SegmentEndReason",
    "UtteranceSegment",
    "AudioIngressController",
    "IngressResult",
    "ConsentRequired",
    "InMemoryMetricsSink",
    "LearningConsent",
    "LearningEventFactory",
    "MetricsSink",
    "PipelineMetric",
    "PrivacyPolicy",
    "TelemetryRecorder",
    "InterpreterRuntime",
    "RuntimeOptions",
    "build_runtime",
    "VoiceResult",
]
