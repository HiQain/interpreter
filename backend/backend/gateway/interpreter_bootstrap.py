from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field

from interpreter.config import InterpreterSettings
from interpreter.warmup import WarmupCoordinator
from interpreter.factory import (
    ProviderCatalog,
    api_keys_from_env,
)
from interpreter.model_registry import TranslationRouteSelector
from interpreter.runtime import (
    InterpreterRuntime,
    RuntimeOptions,
    build_runtime,
)
from interpreter.segmentation import SegmentationConfig
from interpreter.providers.local_catalog import (
    LocalModelSettings,
    build_local_model_catalog,
    build_translation_model_registry,
)
from interpreter.transports.redis_stream import (
    RedisStreamTransport,
)

from .consultation_access import ConsultationAccessProvisioner
from .consultation_lifecycle import ConsultationLifecycleService
from .webrtc_signaling import terminate_signaling_room
from .interpreter_adapter import InterpreterGatewayAdapter
from .interpreter_connections import (
    InterpreterConnectionRegistry,
)
from .interpreter_output import GatewayVoiceWorker
from .interpreter_service import InterpreterGatewayService
from .transcript_archive import TranscriptArchive

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GatewayBootstrapOptions:
    stream_prefix: str = "meduno"
    max_attempts: int = 3
    voice_consumer_group: str = "gateway-voice-delivery"
    voice_consumer_name: str = "gateway-voice-1"
    shutdown_timeout_seconds: float = 5.0

    def __post_init__(self):
        if not self.stream_prefix.strip():
            raise ValueError("stream_prefix cannot be empty")
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        if not self.voice_consumer_group.strip():
            raise ValueError(
                "voice_consumer_group cannot be empty"
            )
        if not self.voice_consumer_name.strip():
            raise ValueError(
                "voice_consumer_name cannot be empty"
            )
        if self.shutdown_timeout_seconds <= 0:
            raise ValueError(
                "shutdown_timeout_seconds must be positive"
            )


@dataclass(slots=True)
class InterpreterGatewayApplication:
    settings: InterpreterSettings
    catalog: ProviderCatalog
    transport: object
    runtime: InterpreterRuntime
    connections: InterpreterConnectionRegistry
    adapter: InterpreterGatewayAdapter
    voice_worker: GatewayVoiceWorker
    service: InterpreterGatewayService
    consultation_lifecycle: ConsultationLifecycleService
    warmup: WarmupCoordinator | None = None
    warmup_blocking: bool = False
    warmup_task: asyncio.Task | None = field(default=None, init=False)

    async def start(self) -> bool:
        if (
            self.warmup_blocking
            and self.warmup is not None
            and not self.warmup.completed
            and (
                self.warmup_task is None
                or self.warmup_task.done()
            )
        ):
            self.warmup_task = asyncio.create_task(
                self._run_warmup(),
                name="meduno-interpreter-warmup",
            )
            await self.warmup_task

        started = await self.service.start()

        # Every backend loads lazily, so without this the first real
        # utterance of a consultation pays for model load and the Parler
        # subprocess spawn. Warming runs in the background so the gateway
        # still accepts connections immediately.
        if (
            started
            and not self.warmup_blocking
            and self.warmup is not None
            and not self.warmup.completed
            and (
                self.warmup_task is None
                or self.warmup_task.done()
            )
        ):
            self.warmup_task = asyncio.create_task(
                self._run_warmup(),
                name="meduno-interpreter-warmup",
            )

        return started

    async def stop(self) -> bool:
        task = self.warmup_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

        try:
            return await self.service.stop()
        finally:
            await asyncio.to_thread(self.catalog.close)

    async def _run_warmup(self):
        report = await self.warmup.run()

        for result in report.results:
            if result.ok:
                LOGGER.info(
                    "Interpreter warmup %s/%s ready in %dms",
                    result.stage,
                    result.provider,
                    result.elapsed_ms,
                )
            else:
                LOGGER.warning(
                    "Interpreter warmup %s/%s failed: %s",
                    result.stage,
                    result.provider,
                    result.detail,
                )

        LOGGER.info(
            "Interpreter warmup finished in %dms (ok=%s)",
            report.elapsed_ms,
            report.ok,
        )
        return report


def build_gateway_application(
    *,
    settings: InterpreterSettings | None = None,
    catalog: ProviderCatalog | None = None,
    transport=None,
    runtime_options: RuntimeOptions | None = None,
    segmentation: SegmentationConfig | None = None,
    bootstrap_options: GatewayBootstrapOptions | None = None,
    api_keys: dict[str, str] | None = None,
    translation_route_selector: TranslationRouteSelector | None = None,
) -> InterpreterGatewayApplication:
    settings = settings or InterpreterSettings.from_env()
    if runtime_options is None:
        runtime_options = RuntimeOptions(
            voice_streaming_enabled=settings.voice_streaming_enabled,
        )

    if (
        catalog is not None
        and settings.translation_routing_mode == "production"
        and translation_route_selector is None
    ):
        raise ValueError(
            "production translation routing with a custom catalog "
            "requires translation_route_selector"
        )

    if catalog is None:
        local_model_settings = LocalModelSettings.from_env()
        catalog = build_local_model_catalog(local_model_settings)

        if translation_route_selector is None:
            has_directional_routes = any(
                model.supported_language_pairs
                for model in local_model_settings.translation_models
            )

            if (
                settings.translation_routing_mode == "production"
                or has_directional_routes
            ):
                translation_route_selector = TranslationRouteSelector(
                    build_translation_model_registry(
                        local_model_settings
                    )
                )

    bootstrap_options = (
        bootstrap_options or GatewayBootstrapOptions()
    )

    # Voice activity is decided here and nowhere else, so it stays
    # tunable without a code change.
    if segmentation is None:
        segmentation = SegmentationConfig.from_env()

    if transport is None:
        transport = RedisStreamTransport.from_url(
            settings.redis_url,
            stream_prefix=bootstrap_options.stream_prefix,
            max_attempts=bootstrap_options.max_attempts,
        )

    runtime = build_runtime(
        settings=settings,
        catalog=catalog,
        transport=transport,
        options=runtime_options,
        segmentation=segmentation,
        translation_routing_mode=settings.translation_routing_mode,
        translation_route_selector=translation_route_selector,
        api_keys=(
            api_keys
            if api_keys is not None
            else api_keys_from_env()
        ),
    )

    connections = InterpreterConnectionRegistry()
    adapter = InterpreterGatewayAdapter(
        runtime=runtime,
        connections=connections,
    )
    outbox_mode = os.environ.get(
        "MEDUNO_CLINICAL_OUTBOX_ENABLED", "false"
    ).strip().lower()
    if outbox_mode not in {"true", "false"}:
        raise ValueError("MEDUNO_CLINICAL_OUTBOX_ENABLED must be true or false")
    failure_outbox = None
    if outbox_mode == "true":
        # Enable only after applying the additive outbox migration to the
        # intended PostgreSQL database and deploying an ACK-capable client.
        from .clinical_failure_outbox import ClinicalFailureOutboxStore
        failure_outbox = ClinicalFailureOutboxStore()

    voice_worker = GatewayVoiceWorker(
        transport=transport,
        adapter=adapter,
        consumer_group=(
            bootstrap_options.voice_consumer_group
        ),
        consumer_name=bootstrap_options.voice_consumer_name,
        # Keeps nothing unless the deployment retains transcripts.
        archive=TranscriptArchive(),
        failure_outbox=failure_outbox,
    )
    service = InterpreterGatewayService(
        pipeline_worker=runtime.worker,
        voice_worker=voice_worker,
        shutdown_timeout_seconds=(
            bootstrap_options.shutdown_timeout_seconds
        ),
    )

    consultation_lifecycle = ConsultationLifecycleService(
        provisioner=ConsultationAccessProvisioner(),
        adapter=adapter,
        signaling_terminator=terminate_signaling_room,
    )

    warmup = None
    if settings.warmup_enabled and settings.warmup_language_pairs:
        warmup = WarmupCoordinator(
            catalog=catalog,
            pairs=settings.warmup_language_pairs,
        )

    return InterpreterGatewayApplication(
        settings=settings,
        catalog=catalog,
        transport=transport,
        runtime=runtime,
        connections=connections,
        adapter=adapter,
        voice_worker=voice_worker,
        service=service,
        consultation_lifecycle=consultation_lifecycle,
        warmup=warmup,
        warmup_blocking=settings.warmup_blocking,
    )
