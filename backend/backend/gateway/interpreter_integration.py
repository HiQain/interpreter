from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

from interpreter.factory import RuntimeConfigurationError
from interpreter.providers.local_catalog import (
    LocalModelConfigurationError,
)
from interpreter.transports.redis_stream import (
    TransportConfigurationError,
)

from .interpreter_bootstrap import (
    build_gateway_application,
)
from .interpreter_router import (
    create_interpreter_router,
)


@dataclass(frozen=True, slots=True)
class InterpreterIntegrationStatus:
    configured: bool
    running: bool
    failed: bool
    detail: str


class InterpreterGatewayIntegration:
    def __init__(
        self,
        *,
        application_factory: Callable = (
            build_gateway_application
        ),
        router_factory: Callable = (
            create_interpreter_router
        ),
    ):
        self.application_factory = application_factory
        self.router_factory = router_factory
        self.application = None
        self.configuration_error: Exception | None = None

    def install(self, fastapi_app):
        try:
            application = self.application_factory()
        except (
            LocalModelConfigurationError,
            RuntimeConfigurationError,
            TransportConfigurationError,
        ) as error:
            self.configuration_error = error
            return False

        self.application = application
        fastapi_app.include_router(
            self.router_factory(
                application=application
            )
        )
        self._register_lifecycle(
            fastapi_app,
            "startup",
            self.start,
        )
        self._register_lifecycle(
            fastapi_app,
            "shutdown",
            self.stop,
        )
        return True

    @staticmethod
    def _register_lifecycle(
        fastapi_app,
        event: str,
        handler,
    ):
        # Compatibility across FastAPI/Starlette versions.
        register = getattr(
            fastapi_app,
            "add_event_handler",
            None,
        )
        if callable(register):
            register(event, handler)
            return

        router = getattr(fastapi_app, "router", None)
        register = getattr(
            router,
            "add_event_handler",
            None,
        )
        if callable(register):
            register(event, handler)
            return

        handlers = getattr(
            router,
            f"on_{event}",
            None,
        )
        if isinstance(handlers, list):
            handlers.append(handler)
            return

        raise RuntimeError(
            f"Cannot register application {event} handler"
        )

    async def start(self):
        if self.application is not None:
            await self.application.start()

    async def stop(self):
        if self.application is not None:
            await self.application.stop()

    def status(self) -> InterpreterIntegrationStatus:
        if self.application is None:
            detail = (
                str(self.configuration_error)
                if self.configuration_error
                else "Interpreter is not installed"
            )
            return InterpreterIntegrationStatus(
                configured=False,
                running=False,
                failed=True,
                detail=detail,
            )

        service_status = self.application.service.status
        return InterpreterIntegrationStatus(
            configured=True,
            running=service_status.running,
            failed=service_status.failed,
            detail=(
                service_status.failure_detail
                or (
                    "running"
                    if service_status.running
                    else "configured"
                )
            ),
        )

    def health_payload(self) -> dict:
        return asdict(self.status())


def install_interpreter_gateway(fastapi_app):
    integration = InterpreterGatewayIntegration()
    integration.install(fastapi_app)
    return integration
