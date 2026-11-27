from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .config import InterpreterSettings
from .events import EventTransport, StreamName
from .factory import ProviderCatalog, build_pipeline
from .handlers import PipelineEventHandler
from .ingress import AudioIngressController
from .model_registry import TranslationRouteSelector
from .orchestrator import InterpreterOrchestrator
from .segmentation import (
    AdaptiveEnergySegmenter,
    SegmentationConfig,
)
from .session import SessionRegistry
from .worker import ReliableEventWorker


@dataclass(frozen=True, slots=True)
class RuntimeOptions:
    session_ttl_seconds: int = 1800
    consumer_group: str = "interpreter-pipeline"
    consumer_name: str = "interpreter-worker-1"
    stale_after_ms: int = 30000
    batch_size: int = 10
    block_ms: int = 1000
    voice_streaming_enabled: bool = False

    def __post_init__(self):
        if self.session_ttl_seconds <= 0:
            raise ValueError(
                "session_ttl_seconds must be positive"
            )
        if not self.consumer_group.strip():
            raise ValueError("consumer_group cannot be empty")
        if not self.consumer_name.strip():
            raise ValueError("consumer_name cannot be empty")


@dataclass(slots=True)
class InterpreterRuntime:
    settings: InterpreterSettings
    sessions: SessionRegistry
    segmenter: AdaptiveEnergySegmenter
    orchestrator: InterpreterOrchestrator
    ingress: AudioIngressController
    handler: PipelineEventHandler
    worker: ReliableEventWorker
    transport: EventTransport


def build_runtime(
    *,
    settings: InterpreterSettings,
    catalog: ProviderCatalog,
    transport: EventTransport,
    options: RuntimeOptions | None = None,
    segmentation: SegmentationConfig | None = None,
    api_keys: Mapping[str, str] | None = None,
    translation_route_selector: TranslationRouteSelector | None = None,
    translation_routing_mode: str = "configured",
) -> InterpreterRuntime:
    options = options or RuntimeOptions()

    sessions = SessionRegistry(
        ttl_seconds=options.session_ttl_seconds
    )
    segmenter = AdaptiveEnergySegmenter(segmentation)
    pipeline = build_pipeline(
        settings,
        catalog=catalog,
        api_keys=api_keys,
        translation_route_selector=translation_route_selector,
        translation_routing_mode=translation_routing_mode,
    )
    orchestrator = InterpreterOrchestrator(
        sessions=sessions,
        pipeline=pipeline,
    )
    ingress = AudioIngressController(
        sessions=sessions,
        segmenter=segmenter,
        transport=transport,
        output_stream=StreamName.AUDIO_INPUT,
    )
    handler = PipelineEventHandler(
        orchestrator=orchestrator,
        transport=transport,
        output_stream=StreamName.VOICE_OUTPUT,
        voice_streaming_enabled=(
            options.voice_streaming_enabled
        ),
    )
    worker = ReliableEventWorker(
        transport=transport,
        input_stream=StreamName.AUDIO_INPUT,
        consumer_group=options.consumer_group,
        consumer_name=options.consumer_name,
        handler=handler,
        stale_after_ms=options.stale_after_ms,
        batch_size=options.batch_size,
        block_ms=options.block_ms,
    )

    return InterpreterRuntime(
        settings=settings,
        sessions=sessions,
        segmenter=segmenter,
        orchestrator=orchestrator,
        ingress=ingress,
        handler=handler,
        worker=worker,
        transport=transport,
    )
