# MEDUNO Step 16A — Synthetic-only RunPod staging gate

This is **not** clearance for real patient data or clinical production. Use
synthetic accounts, speech, and records only. No external exposure of Redis,
Postgres, or Jupyter. Do not retain transcripts or recordings.

## Pod setup (after provisioning; not on the local WSL machine)

1. Copy `runpod.env.example` into a **private** pod-only environment file,
   fill all secrets independently (at least 32 characters), set
   `MEDUNO_CLINICAL_OUTBOX_ENABLED=false`, and leave
   `MEDUNO_CLINICAL_REDIS_URL=` empty. Never upload the filled file.
2. Redis must bind to `127.0.0.1`, protected mode must be enabled, and Redis
   must require a strong password stored in an owner-only configuration file.
   Do **not** start Redis using the earlier unauthenticated
   `redis-server --daemonize yes` example. Only expose gateway port 8000 via
   RunPod's managed HTTPS proxy; never publish Redis port 6379.
3. Set `MEDUNO_REDIS_URL=redis://:PASSWORD@127.0.0.1:6379/0` in the **private**
   pod environment, substituting the actual password (URL-encode reserved
   characters). Never commit it or print it in logs.
4. Set `FORWARDED_ALLOW_IPS` to the verified trusted ingress proxy IP/CIDR;
   do not blindly set `*`. Start Uvicorn with **`--workers 1`**.
5. With the private environment loaded, run the **no-network** preflight:
   `python -m deploy.check_synthetic_staging` with `PYTHONPATH` including
   the backend directory. Then manually check Redis bind/auth/firewall,
   model licences/revisions, pod ingress, and two-network calls.
6. Gate exit requires warm models, both Urdu->English and English->Urdu
   synthetic voice/caption playback, and measured per-stage p50/p95 latency.

The preflight validates environment strings only. It cannot prove that Redis
has actually bound to loopback, the gateway uses one worker, that ports are
closed, or that clinical model licensing is approved. Those are separate
manual acceptance gates.

For synthetic staging only, SQLite may be used on a single pod; records on
an ephemeral pod can be lost. Never reuse this staging acceptance for a
real-patient pilot or enterprise release.
