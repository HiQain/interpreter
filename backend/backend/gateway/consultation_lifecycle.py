from __future__ import annotations

import asyncio


class ConsultationLifecycleError(RuntimeError):
    pass


class ConsultationLifecycleService:
    def __init__(self, *, provisioner, adapter, signaling_terminator):
        self.provisioner = provisioner
        self.adapter = adapter
        self.signaling_terminator = signaling_terminator

    async def revoke(self, *, consultation_id: str) -> bool:
        if not isinstance(consultation_id, str) or not consultation_id.strip():
            raise ValueError("consultation_id is required")
        consultation_id = consultation_id.strip()

        removed = await self.provisioner.revoke(
            consultation_id=consultation_id,
        )

        results = await asyncio.gather(
            self.adapter.terminate_consultation(consultation_id),
            self.signaling_terminator(consultation_id),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise ConsultationLifecycleError(
                    "Access revoked but active consultation cleanup failed"
                ) from result

        return removed
