# Phase 04 runtime reliability validation — 2026-10-28

## Checkpoint

- Branch: `phase/04-runtime-reliability`
- Implementation commit: `28a09226234fca7e80338fdc9dc92442da0cfe7b`
- Scope: persistent Parler subprocess timeout, termination, restart and recovery
- Validation environment: Google Colab, Python 3.13
- Repository state after validation: clean

## Implemented reliability controls

The persistent Parler voice worker now supports:

- a configurable positive response timeout;
- bounded worker-output buffering;
- termination of a worker that stops responding;
- a one-second graceful termination window;
- forced kill fallback when graceful termination fails;
- clearing stale process, reader thread and response queue state;
- automatic creation of a fresh worker on the next request;
- reuse of a healthy recovered worker;
- equivalent timeout handling for streaming and non-streaming synthesis;
- per-voice `response_timeout_seconds` configuration.

The bounded output queue has a maximum size of one item. This applies
backpressure to an incorrect or noisy worker and prevents unbounded memory
growth from worker stdout.

## Automated regression validation

The complete project regression suite passed after the implementation:

- Backend tests: 434 passed, 4 skipped
- Frontend tests: 140 passed
- Frontend lint: passed
- Frontend production build: passed
- Repository whitespace validation: passed
- Working tree after validation: clean

## Live Redis integration

The live Redis transport integration suite ran against:

`redis://127.0.0.1:6379/15`

All four tests passed:

1. publish, read and acknowledge;
2. failed delivery retry followed by acknowledgement;
3. maximum-attempt dead-letter delivery;
4. stale pending delivery recovery.

Result: `Ran 4 tests ... OK`.

## Real subprocess timeout and recovery smoke

A real operating-system subprocess was used as a controlled Parler worker.
This test did not mock process termination.

### Forced stalled worker

The first worker accepted a request and deliberately produced no response.

Observed result:

- configured timeout: `0.25 seconds`;
- measured timeout: `0.255 seconds`;
- error: `Parler subprocess timed out after 0.25 seconds`;
- stalled worker PID: `8422`;
- stalled worker terminated: yes;
- synthesizer process reference cleared: yes.

### Fresh-worker recovery

The request after the timeout started a new process.

Observed result:

- recovery worker PID: `8428`;
- PID differed from the stalled worker: yes;
- returned audio: `recovered-wav`;
- sample rate: `44100`;
- channels: `1`;
- encoding: `wav`;
- duration: `125 ms`.

This confirms that the inference lock was released after failure and that a
timed-out request did not permanently block later voice requests.

### Streaming after recovery

The recovered persistent worker was then used for streaming synthesis.

Observed result:

- emitted chunks: `1`;
- first chunk index: `0`;
- first chunk payload: `stream-chunk`;
- final audio payload: `stream-complete`;
- successful worker PID remained `8428`;
- no unnecessary third worker was created.

This confirms that a healthy recovered worker remains persistent and supports
both ordinary and streaming synthesis.

### Cleanup

Both controlled worker processes were stopped before the test ended.

- orphan fake workers: none;
- smoke-test return code: `0`;
- repository modifications caused by runtime validation: none.

## Conclusion

Phase 04 runtime validation demonstrates that a stalled persistent Parler
worker no longer blocks the voice pipeline indefinitely. The worker is bounded
by a response timeout, terminated when unhealthy, replaced on demand, and the
replacement remains reusable for subsequent streaming and non-streaming
requests.

## Normal gateway shutdown validation

A second Phase 04 checkpoint added explicit lifecycle cleanup for healthy
persistent model resources during normal gateway shutdown.

### Cleanup ownership chain

The shutdown path now follows this ownership chain:

1. `InterpreterGatewayApplication.stop()`
2. `ProviderCatalog.close()`
3. `RoutedVoiceEngine.close()`
4. `LazyParlerVoiceBackend.close()`
5. `LazyResource.close()`
6. `ParlerSubprocessSynthesizer.close()`

The provider catalog closes each unique engine only once. The routed voice
engine also deduplicates shared backends, so a backend configured for both a
language default and a role-specific voice is not closed twice.

A closed lazy resource clears its stored value. This makes cleanup idempotent
and permits a fresh resource to be loaded if the application object is reused.

### Automated regression results

After the lifecycle implementation:

- targeted shutdown and provider tests: `73 passed`;
- complete backend suite: `439 passed`, `4 skipped`;
- complete frontend suite: `140 passed`;
- frontend lint: passed;
- frontend production build: passed;
- whitespace validation: passed.

### Real application lifecycle smoke

A real operating-system child process acted as a healthy persistent Parler
worker while the interpreter gateway service was running.

Before shutdown:

- application retained the provider catalog: yes;
- gateway service started: yes;
- voice synthesis returned `healthy-persistent-worker`;
- sample rate: `24000`;
- lazy backend loaded: yes;
- worker count: `1`;
- worker PID: `13158`;
- child process alive: yes.

After `await application.stop()`:

- gateway service stopped: yes;
- child process terminated by application: yes;
- synthesizer process reference cleared: yes;
- lazy backend resource released: yes;
- a second stop returned `False`;
- the second stop remained safe and idempotent;
- orphan child processes: none;
- smoke-test return code: `0`.

Result:

`Application → catalog → voice → Parler cleanup: PASS`

### Phase 04 reliability conclusion

Phase 04 now covers both failure recovery and orderly shutdown:

- a stalled worker is timed out and terminated;
- the next request starts a fresh worker;
- the healthy replacement stays persistent;
- streaming and non-streaming synthesis recover;
- normal gateway shutdown terminates a healthy persistent worker;
- repeated shutdown is safe;
- no controlled child process remains orphaned.
