# Deploying MEDUNO Interpreter V2 to a RunPod GPU pod

The gateway and the pipeline worker run in one process, so a single
uvicorn on port 8000 is the whole backend. RunPod publishes that as
`https://<POD_ID>-8000.proxy.runpod.net`, which is HTTPS, and the
browser needs HTTPS before it will hand over a microphone.

Pick a pod with a 4090 or better and at least 40 GB of disk: Whisper,
both IndicTrans2 directions, NLLB and Parler together are a large
download.

---

## 1. Upload and extract

From the workstation:

```bash
scp -P <POD_SSH_PORT> meduno-backend-INTEGRATED-20260923.tar.gz \
    root@<POD_HOST>:/workspace/
```

On the pod:

```bash
cd /workspace
tar -xzf meduno-backend-INTEGRATED-20260923.tar.gz
cd meduno
```

## 2. Redis

The pipeline hands work between stages over Redis streams.

```bash
apt-get update && apt-get install -y redis-server
redis-server --daemonize yes
redis-cli ping      # PONG
```

## 3. Python environments

Two, because Parler's dependencies conflict with the gateway's.

```bash
python3 -m venv /workspace/venvs/meduno-interpreter
/workspace/venvs/meduno-interpreter/bin/pip install -U pip
/workspace/venvs/meduno-interpreter/bin/pip install -r requirements.txt
/workspace/venvs/meduno-interpreter/bin/pip install \
    torch torchaudio --index-url https://download.pytorch.org/whl/cu128
/workspace/venvs/meduno-interpreter/bin/pip install \
    openai-whisper transformers sentencepiece piper-tts \
    IndicTransToolkit soundfile

python3 -m venv /workspace/venvs/meduno-parler-tts
/workspace/venvs/meduno-parler-tts/bin/pip install -U pip
/workspace/venvs/meduno-parler-tts/bin/pip install \
    git+https://github.com/huggingface/parler-tts.git soundfile
```

`requirements-runpod-asr.txt` and `requirements-runpod-tts.txt` are
frozen snapshots of environments that worked; use them if a fresh
install pulls an incompatible version.

## 4. Piper voice files

Copy `models/piper/` from the V1 tree, or download a voice:

```bash
mkdir -p /workspace/meduno/models/piper/en_US-lessac-medium
cd /workspace/meduno/models/piper/en_US-lessac-medium
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
```

## 5. Configuration

```bash
cd /workspace/meduno
cp deploy/runpod.env.example .env.runpod
```

Edit `.env.runpod` and set every value marked CHANGE: the existing
application secrets, the separate security-audit,
email-verification and password-reset secrets, `MEDUNO_CORS_ORIGINS`,
`MEDUNO_PUBLIC_APP_URL`, SMTP credentials, `FORWARDED_ALLOW_IPS`,
and the Piper model paths. Then:

```bash
set -a && . ./.env.runpod && set +a
```

`MEDUNO_CORS_ORIGINS` must be the exact origin the browser loads the UI
from, scheme and port included.

WebSocket connections must use the authenticated
`POST /websocket-ticket` exchange. Generate
`MEDUNO_WS_TICKET_SECRET` independently from the JWT, rate-limit,
verification, and password-reset secrets, and keep
`MEDUNO_WS_TICKET_TTL_SECONDS=30`. The reusable JWT is sent only in the
HTTP Authorization header; it must never appear in a WebSocket URL.
Tickets are bound to the account, authentication version, consultation,
purpose, role and language as applicable. Redis stores only an HMAC
digest, and atomic consumption makes each ticket usable once.

### WebSocket ticket abuse protection

Ticket requests for signaling and interpretation share a
Redis-backed atomic fixed-window policy. The defaults are
30 requests per authenticated account and 120 requests per
direct client network address during each 60-second window.

Configure `MEDUNO_WS_TICKET_ACCOUNT_LIMIT`,
`MEDUNO_WS_TICKET_NETWORK_LIMIT` and
`MEDUNO_WS_TICKET_WINDOW_SECONDS` independently for the
deployment. All values must be positive integers.

Both counters are checked before consultation membership
authorization and ticket issuance. The counters use HMAC
digests rather than plaintext account identities or addresses.

Exceeding either limit returns HTTP `429` with `Retry-After`.
Redis failure or an unavailable client address returns HTTP
`503` and prevents ticket issuance. Clients must respect
`Retry-After` and use bounded exponential backoff with
jitter for transient failures; they must not retry in a tight
loop.

Configure the ASGI trusted-proxy boundary correctly so the
network limit uses the real trusted client address rather
than a forged header or a shared proxy address.

These defaults are a starting point, not a measured
production capacity guarantee. Test legitimate multi-tab,
reconnect and shared-network scenarios before launch.


Email ownership verification is mandatory in production. Configure
`MEDUNO_EMAIL_VERIFICATION_MODE=smtp`, keep
`MEDUNO_DEV_AUTO_VERIFY=0`, give
`MEDUNO_EMAIL_VERIFICATION_SECRET` its own random value of at least 32
bytes, and set `MEDUNO_PUBLIC_APP_URL` to the public HTTPS frontend
origin. Production startup rejects the development bypass even if an
operator accidentally enables it. Do not point the public URL at the
gateway API: emailed links open the frontend route `/verify-email`,
which removes the raw token from browser history before submitting it
to the API.

SMTP uses authenticated STARTTLS with bounded connection and I/O
timeouts. The default link lifetime is 86,400 seconds (24 hours), links
are single-use, and only an HMAC digest is stored in the database.
Never commit SMTP credentials or a real verification secret.

Durable security audit records use bounded action, outcome and
reason codes. Raw actor, network and resource identifiers are never
stored in the audit table; they are converted to domain-separated keyed
HMAC digests using `MEDUNO_AUDIT_SECRET`. Generate that secret
independently from the JWT, WebSocket-ticket, rate-limit,
email-verification and password-reset secrets. Operational JSON logs do
not include raw identifiers or free-text failure details.

The audit writer uses its own database transaction. A persistence
failure is logged in sanitized form and cannot fail the primary request.
Restrict direct access to the audit table. The application runtime
inserts events but does not perform automatic deletion; retention
cleanup is an explicit operator action. `MEDUNO_AUDIT_RETENTION_DAYS`
defaults to 365 and accepts values from 30 through 2555 days.

Password recovery is also mandatory in production. Set
`MEDUNO_PASSWORD_RESET_MODE=smtp`, generate an independent
`MEDUNO_PASSWORD_RESET_SECRET` of at least 32 bytes, and set
`MEDUNO_PASSWORD_RESET_TTL_SECONDS=1800` for the recommended 30-minute
lifetime unless the security policy requires a shorter value. Reset
links open `/reset-password`, are
single-use, store only an HMAC digest, and successful use invalidates
every other reset link for that account. Password-reset delivery reuses
the verified STARTTLS SMTP boundary but never reuses the verification
token secret.

Signup, login and verification resend are protected by Redis-backed
identity and direct-network limits. The defaults in `.env.runpod` allow
3 signup attempts per identity and 20 per network each hour, plus 10
login attempts per identity-and-network pair and 100 per network every
five minutes.

Password-reset requests have an independent policy with the same
safe defaults: one request per identity per 60 seconds, five per identity
per day, and 50 per direct network per day. Known, unknown and unverified
addresses receive the same neutral response. Redis enforcement runs
before token creation, database work and SMTP delivery.

Verification resend has its own policy: one request per identity per
60 seconds, five per identity per day, and 50 per direct network per
day. Known and unknown addresses consume the same counters. A resend
creates another valid single-use link without invalidating an earlier
unexpired link; successful verification invalidates every remaining
link. Expired and consumed token rows are cleaned during issuance, and
a database hard cap suppresses further delivery without exposing
whether the account exists.

Authentication and resend fail closed with `503` if Redis cannot answer
within the configured one-second connection/read timeout.

The gateway uses the client address supplied by the ASGI server and does
not trust `X-Forwarded-For` directly. Set `FORWARDED_ALLOW_IPS` to the
actual RunPod proxy address or CIDR. Use `*` only when firewall/network
policy makes port 8000 reachable exclusively through that managed proxy;
otherwise callers could forge their own rate-limit address.

## 6. Database

The migration chain assumes the base tables exist, so an empty database
needs this rather than `alembic upgrade head`:

```bash
/workspace/venvs/meduno-interpreter/bin/python -m scripts.init_database
```

Upgrading a database that already has data instead takes:

```bash
cd gateway && /workspace/venvs/meduno-interpreter/bin/python -m alembic upgrade head
```

Migrations read `MEDUNO_DATABASE_URL`, so they always run against the
database the gateway itself opens.

Run the migration before invoking audit maintenance. Schedule this
command daily using the same environment and database configuration as
the gateway:

```bash
cd /workspace/meduno/backend
/workspace/venvs/meduno-interpreter/bin/python -m gateway.security_audit_maintenance
```

The command deletes only security-audit events strictly older than the
configured retention boundary and reports the number removed. It does
not alter other application records.

## 7. Start the gateway

```bash
cd /workspace/meduno
/workspace/venvs/meduno-interpreter/bin/uvicorn gateway.main:app \
    --host 0.0.0.0 --port 8000 \
    --ws-max-size 524288 --ws-max-queue 8 \
    --proxy-headers \
    --forwarded-allow-ips "$FORWARDED_ALLOW_IPS"
```

First start downloads the models, which takes a while. Watch for:

```
Interpreter warmup asr/local_whisper ready in ...ms
Interpreter warmup translation/... ready in ...ms
Interpreter warmup voice/... ready in ...ms
Interpreter warmup finished in ...ms (ok=True)
```

Until that appears the first real utterance will still be slow. A stage
reporting `ok=False` names what failed and the gateway keeps serving, so
check the log rather than assuming warm.

Check it is up: `curl http://127.0.0.1:8000/health/redis`

## 8. Accounts and consultation access

Both WebSockets refuse a participant who is not assigned to the
consultation. There is deliberately no HTTP route to grant that, since
an authenticated user could otherwise write themselves into any
consultation. **Skipping this step looks exactly like a broken
deployment: both clients connect and are immediately closed with 1008.**

```bash
BASE=http://127.0.0.1:8000

curl -s -X POST $BASE/signup -H 'Content-Type: application/json' \
  -d '{"email":"patient@example.com","name":"Patient","password":"..."}'
curl -s -X POST $BASE/signup -H 'Content-Type: application/json' \
  -d '{"email":"doctor@example.com","name":"Doctor","password":"..."}'

# In production, each participant must open the single-use verification
# link delivered by email before login or consultation provisioning.
# Signup and resend responses are deliberately neutral, so they do not
# reveal whether an email address is already registered.

/workspace/venvs/meduno-interpreter/bin/python -m scripts.provision_consultation \
    --consultation demo \
    --patient patient@example.com \
    --doctor doctor@example.com
```

Each participant signs in with their own account and the consultation
then appears in their list, so nobody types a room id. Revoke with
`--consultation demo --revoke`.

### Existing-account verification rollout

Migration `a6d4e91f2c70` deliberately leaves every existing account
unverified. It never treats possession of an old password or database
row as proof of current email ownership.

Before upgrading a database with existing users, configure and test SMTP.
After the upgrade, an existing user signs in with their current password.
A correct password for an unverified account opens the same neutral
verification screen used after signup. The user requests a new link,
opens it, and sets a replacement password while verifying ownership.

Wrong passwords continue to receive the generic authentication failure,
so this recovery flow does not reveal whether an account exists. Do not
manually update `users.email_verified`, and do not add an operator bypass:
consultation provisioning intentionally rejects unverified participants.

A participant's side of a consultation comes from the assignment, not
from a choice in the browser: whoever is recorded as the patient joins
as the patient. The same account can be the doctor in one consultation
and the patient in another.

## 9. Frontend

On the workstation, point `frontend/.env.production` at the pod. The
pod id changes every time a pod is recreated, so this and
`MEDUNO_CORS_ORIGINS` have to move together.

```
VITE_API_BASE=https://<POD_ID>-8000.proxy.runpod.net
VITE_SIGNAL_WS_BASE=wss://<POD_ID>-8000.proxy.runpod.net/ws/signal
VITE_INTERPRETER_V2_WS_URL=wss://<POD_ID>-8000.proxy.runpod.net/ws/interpreter/v2
VITE_USE_AUDIO_WORKLET=1
```

```bash
npm run build
scp -P <POD_SSH_PORT> -r dist root@<POD_HOST>:/workspace/ui
```

Serve it on a port the pod also exposes:

```bash
cd /workspace/ui && python3 -m http.server 5173
```

`dist/meduno-mic-worklet.js` must be served alongside `index.html`.
Microphone capture falls back to the main thread without it, silently.

---

## Checking a live call

Two browsers, two accounts. Each signs in, opens the consultation from
their list, and joins. One places the call, the other answers. Then both
turn interpreting on.

| What to look at | Where |
|---|---|
| Warm-up finished | gateway log |
| Consultation appears after sign in | consultation list |
| Ring, answer, decline, hang up | call overlay |
| Junk and cut sentences | translated output and transcript |
| Captions arrive before the voice | transcript panel |
| Saving the transcript | Save / JSON in the transcript panel |
| Voice per speaker, stable across turns | listen |
| Latency breakdown | strip under the controls |
| Barge-in | talk over the translation |
| Ducking | original stays quietly audible |
| Worklet loaded | DevTools console, no `addModule` error |

The latency panel splits the wait into endpointing, pipeline, network
and playback. Endpointing is the VAD hangover and is expected to be the
largest part; it is what `MEDUNO_VAD_HANGOVER_MS` buys.

## When something fails

| Symptom | Cause |
|---|---|
| Both clients closed with 1008 | consultation access not provisioned, or a participant email is not verified |
| Verification email is not delivered | SMTP settings are incomplete, rejected, or unreachable |
| Verification link opens the wrong host | `MEDUNO_PUBLIC_APP_URL` is not the public frontend HTTPS origin |
| Password-reset email is not delivered | password-reset mode/secret or shared SMTP settings are incomplete |
| Password-reset link is rejected | the link is expired, already used, or superseded by a successful reset |
| Login returns 403 after signup | the account has not completed email verification |
| Call page cannot reach the API | `MEDUNO_CORS_ORIGINS` does not match the UI origin |
| "requires streaming translation output" | `MEDUNO_VOICE_STREAMING_ENABLED` is not 1 |
| No microphone prompt | page not served over HTTPS |
| First turn very slow | warm-up has not finished, or is disabled |
| `no such table: consultation_access` | step 6 run against a different `MEDUNO_DATABASE_URL` |
| Voice differs between turns | Parler voice has no `seed` |
| "Connection is too slow" | audio now streams continuously; see below |

## Transcripts

Participants can save the transcript from the panel during the call,
which needs nothing from the server.

Keeping it on the server is separate and off by default, because it is
clinical conversation. Set `MEDUNO_RETAIN_TRANSCRIPTS=1` to keep turns,
and either participant can then read the record at
`GET /consultations/{id}/transcript` or erase it with `DELETE` on the
same path. The table exists either way, so turning retention on does not
need a migration mid-consultation.

Microphone audio is streamed continuously rather than only while
speaking, because the segmenter needs true silence to calibrate its
noise floor. At 48 kHz that is roughly 770 kbit/s upstream. If the
bandwidth guard trips on a slow link, downsampling the capture to 16 kHz
cuts it to a third and is the next thing to do.
