import React, { useEffect, useMemo, useRef, useState } from "react";
import { makePeerConnection } from "../webrtc/peer";
import { makeSignalWS } from "../api/signaling";
import {
  attachLocalMedia,
  describeMediaError,
  describeVideoUnavailable,
  planIncomingOffer,
  requestUserMedia,
  waitForSocketOpen,
} from "../webrtc/negotiation.js";
import { buildInterpreterV2Url } from "../rtls/interpreterV2Url.js";
import { PcmPlaybackQueue } from "../rtls/pcmPlaybackQueue.js";
import { createInterpreterOutputHandler } from "../rtls/interpreterOutput.js";
import { createMicrophoneUplink } from "../rtls/microphoneUplink.js";
import {
  buildLatencyReport,
  createClockOffsetEstimator,
} from "../rtls/latencyReport.js";
import { createBargeInDetector } from "../rtls/bargeIn.js";
import { createDuckingController } from "../rtls/originalAudioDucking.js";
import { startMicrophoneCapture } from "../rtls/microphoneCapture.js";
import { createTranscriptLog } from "../rtls/transcriptLog.js";
import { buildTranscriptFile } from "../rtls/transcriptExport.js";
import { createCallSession } from "../rtls/callSession.js";
import { resolveAsrVocabulary } from "../rtls/asrVocabulary.js";
import "../styles/call.css";

const RTL_LANGUAGES = new Set(["ur", "ar", "fa", "he", "ps", "sd"]);

const LANGUAGE_NAMES = {
  ur: "Urdu",
  en: "English",
};

function direction(language) {
  return RTL_LANGUAGES.has(language) ? "rtl" : "ltr";
}

// Capture runs on the audio thread, so a React render cannot delay it
// and drop microphone frames.
//
// The worklet is served from public/ as a real file rather than
// bundled. Vite would inline a file this small as a base64 data: URL,
// which addModule() accepts but a strict script-src policy blocks, and
// the failure is silent: capture quietly drops back to the main thread.
const MIC_WORKLET_URL = "/meduno-mic-worklet.js";
const CAPTURE_FRAME_SIZE = 1024;

// How often the clock offset is re-sampled. The tightest round trip
// wins, so occasional pings are enough.
const CLOCK_PING_INTERVAL_MS = 5000;

// How long after translated audio ends the microphone stays shut, so the
// speaker's own output is not re-captured. Needs tuning against a real
// consultation on real hardware.
const ECHO_TAIL_SECONDS = 0.25;

// Interrupting has to clear the echo of the translation itself, so it
// takes sound that is both louder and sustained. Tune on real hardware.
const BARGE_IN_ACTIVATION_RMS = 0.06;
const BARGE_IN_SUSTAIN_MS = 220;

// The original speaker is silenced while interpreting is on, so each
// participant hears only their own language. Without interpreting the
// original plays at full volume.
const ORIGINAL_LISTENING_VOLUME = 0;
const ORIGINAL_DUCKED_VOLUME = 0;

function interpreterEndpoint() {
  const explicit = import.meta.env.VITE_INTERPRETER_V2_WS_URL;
  if (explicit) return explicit;
  const url = new URL(window.location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  url.port = "8000";
  url.pathname = "/ws/interpreter/v2";
  url.search = "";
  url.hash = "";
  return url.toString();
}

export default function CallWebRTC({
  consultationId,
  role,
  counterpart,
  profile,
  api,
  asrVocabulary: configuredAsrVocabulary = null,
  onLeave = () => {},
}) {
  const localVideo = useRef(null);
  const remoteVideo = useRef(null);

  const pcRef = useRef(null);
  const wsRef = useRef(null);
  const streamRef = useRef(null);

  const rtlsRef = useRef(null);
  const rtlsGenerationRef = useRef(0);
  const [rtlsNotice, setRtlsNotice] = useState("");

  // Camera, microphone and connection problems that the person needs to
  // see, whether they are still in the lobby or already in the room.
  const [mediaNotice, setMediaNotice] = useState("");

  // The consultation and the role within it are decided by the
  // assignment, not chosen here: a participant cannot pick their own
  // side of a consultation.
  const room = consultationId;
  const [srcLang, setSrcLang] = useState("ur");

  const asrVocabulary = useMemo(
    () => resolveAsrVocabulary({
      language: srcLang,
      configured: configuredAsrVocabulary,
      profile,
    }),
    [configuredAsrVocabulary, profile, srcLang],
  );

  const [status, setStatus] = useState("idle");
  const [remote, setRemote] = useState("no-remote");

  const [micOn, setMicOn] = useState(false);
  const [camOn, setCamOn] = useState(false);

  const [rtlsStatus, setRtlsStatus] = useState("off");

  const [jitterMs, setJitterMs] = useState(140);
  const [latency, setLatency] = useState(null);

  // Dialing. Joining the consultation makes you reachable; the call
  // itself is placed and answered on top of that.
  const callRef = useRef(null);
  const callerRef = useRef(false);
  const [callState, setCallState] = useState("idle");
  const [callPeer, setCallPeer] = useState(null);
  const [callReason, setCallReason] = useState("");

  // Captions. Held in memory for the length of the call only.
  const transcriptRef = useRef(null);
  const [turns, setTurns] = useState([]);
  const [showTranscript, setShowTranscript] = useState(true);
  const transcriptEndRef = useRef(null);

  const joined = status !== "idle";
  const translating = ["connecting", "waiting", "on"].includes(
    rtlsStatus,
  );

  // With translation off the original call plays normally. With it on,
  // the ducking controller drives the level from the audio callback, so
  // this only has to restore full volume when translation stops.
  useEffect(() => {
    const media = remoteVideo.current;
    if (!media) return;

    const translationActive = rtlsStatus === "on";
    media.muted = false;

    if (!translationActive) {
      media.volume = 1;
    }

    if (!translationActive) {
      media.play?.().catch(() => {});
    }
  }, [rtlsStatus]);

  // =========================================================
  // REMOTE TRANSLATION ROUTING
  // =========================================================

  function stopPlaybackHard() {
    rtlsRef.current?.queue.clear();
  }

  function stopRTLS() {
    rtlsGenerationRef.current += 1;
    const current = rtlsRef.current;
    rtlsRef.current = null;
    setRtlsStatus("off");
    if (!current) return Promise.resolve();

    clearTimeout(current.timer);
    clearInterval(current.pingTimer);
    current.ready = false;
    current.micCapture?.stop();
    current.queue.clear();
    if (current.ws) {
      current.ws.onopen = null;
      current.ws.onmessage = null;
      current.ws.onerror = null;
      current.ws.onclose = null;
      try { current.ws.close(); } catch {}
    }
    // Capture nodes are disconnected by micCapture.stop() above.
    return Promise.allSettled(
      [current.capture, current.playback].map(async (context) => {
        if (context.state !== "closed") await context.close();
      }),
    );
  }

  async function startRTLS() {
    if (rtlsRef.current) return;
    const micTrack = streamRef.current?.getAudioTracks()[0];
    if (!micTrack || micTrack.readyState !== "live") {
      setRtlsNotice("Start the call and allow microphone access first.");
      return;
    }
    const generation = ++rtlsGenerationRef.current;
    const consultationId = room.trim();
    let capture;
    let playback;
    let current;
    setRtlsNotice("");
    setRtlsStatus("connecting");

    try {
      const ticket = await api.websocketTicket({
        purpose: "interpreter",
        consultationId,
        role,
        language: srcLang,
      });
      const url = buildInterpreterV2Url({
        endpoint: interpreterEndpoint(),
        ticket,
        consultationId,
        role,
        language: srcLang,
      });
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      playback = new AudioContext({ latencyHint: "interactive" });
      capture = new AudioContext({ latencyHint: "interactive" });
      const queue = new PcmPlaybackQueue({
        context: playback,
        initialBufferMs: jitterMs,
      });
      current = {
        capture, playback, queue, micCapture: null,
        ws: null, ready: false, metadataAccepted: false,
        participantId: null, receive: null, timer: null,
        uplink: null,
        clock: createClockOffsetEstimator(),
        pingTimer: null,
        pingSentAtMs: null,
        duck: createDuckingController({
          setVolume: (value) => {
            const media = remoteVideo.current;
            if (!media) return;
            media.muted = false;
            media.volume = value;
          },
          listeningVolume: ORIGINAL_LISTENING_VOLUME,
          duckedVolume: ORIGINAL_DUCKED_VOLUME,
        }),
        bargeIn: createBargeInDetector({
          activationRms: BARGE_IN_ACTIVATION_RMS,
          sustainMs: BARGE_IN_SUSTAIN_MS,
          onBargeIn: () => {
            // Drop the translation being spoken and every chunk still
            // queued behind it, so the new turn takes priority.
            queue.clear();
            setRtlsNotice("");
          },
        }),
      };
      rtlsRef.current = current;
      const isCurrent = () =>
        rtlsRef.current === current && rtlsGenerationRef.current === generation;
      const fail = (detail) => {
        if (!isCurrent()) return;
        void stopRTLS();
        setRtlsNotice(detail);
        setRtlsStatus("error");
      };

      await Promise.all([playback.resume(), capture.resume()]);
      if (!isCurrent()) return;
      if (playback.state !== "running" || capture.state !== "running") {
        throw new Error("Audio permission required");
      }

      const ws = new WebSocket(url);
      current.ws = ws;
      ws.binaryType = "arraybuffer";
      current.uplink = createMicrophoneUplink({
        send: (frame) => ws.send(frame),
        // Covers the acoustic delay from speaker back into the mic.
        isPlaybackActive: () => queue.isActive(ECHO_TAIL_SECONDS),
      });
      current.timer = setTimeout(
        () => fail("Interpreter connection timed out. Please try again."),
        15000,
      );

      ws.onopen = () => {
        if (!isCurrent()) return;
        ws.send(JSON.stringify({
          type: "audio_meta",
          sample_rate: capture.sampleRate,
          channels: 1,
          format: "pcm_s16le",
          chunk_samples: CAPTURE_FRAME_SIZE,
          client: "meduno-web-v2",
          asr_vocabulary: asrVocabulary,
        }));

        const ping = () => {
          if (!isCurrent() || ws.readyState !== WebSocket.OPEN) return;
          current.pingSentAtMs = Date.now();
          ws.send(JSON.stringify({
            type: "ping",
            client_time_ms: current.pingSentAtMs,
          }));
        };

        ping();
        current.pingTimer = setInterval(ping, CLOCK_PING_INTERVAL_MS);
      };

      ws.onmessage = (event) => {
        if (!isCurrent() || typeof event.data !== "string") return;
        try {
          const message = JSON.parse(event.data);
          if (["interpreter.ready", "interpreter.waiting"].includes(message?.type)) {
            if (
              message.consultation_id !== consultationId ||
              typeof message.participant_id !== "string" ||
              !message.participant_id.trim() ||
              (current.participantId &&
                current.participantId !== message.participant_id)
            ) throw new Error("Invalid interpreter identity");

            clearTimeout(current.timer);
            current.participantId = message.participant_id;
            transcriptRef.current ??= createTranscriptLog({
              consultationId,
              participantId: current.participantId,
            });
            current.receive ??= createInterpreterOutputHandler({
              consultationId,
              participantId: current.participantId,
              queue,
              onFailure: (notice) => {
                if (isCurrent()) setRtlsNotice(notice.detail);
              },
              onLatency: ({ marks, scheduledAtSeconds }) => {
                if (!isCurrent()) return;

                const report = buildLatencyReport({
                  marks,
                  clientReceivedAtMs: Date.now(),
                  playbackDelayMs:
                    scheduledAtSeconds === null
                      ? null
                      : (scheduledAtSeconds - playback.currentTime)
                        * 1000,
                  serverClockOffsetMs: current.clock.offsetMs,
                });

                if (report) setLatency(report);
              },
            });
            current.ready =
              message.type === "interpreter.ready" && message.ready === true;
            setRtlsStatus(
              current.ready && current.metadataAccepted ? "on" : "waiting",
            );
          } else if (message?.type === "audio_meta.accepted") {
            if (
              message.sample_rate !== capture.sampleRate ||
              message.channels !== 1 ||
              message.encoding !== "pcm_s16le" ||
              (
                message.asr_vocabulary_source !== "server" &&
                message.asr_vocabulary_count !== asrVocabulary.length
              )
            ) throw new Error("Audio metadata mismatch");
            current.metadataAccepted = true;
            if (current.ready) setRtlsStatus("on");
          } else if (message?.type === "pong") {
            // Anchors the server clock so the network hop in the
            // latency report can be read across two devices.
            current.clock.accept({
              clientSentAtMs: current.pingSentAtMs,
              serverTimeMs: message.server_time_ms,
              clientReceivedAtMs: Date.now(),
            });
          } else if (message?.type === "transcript.ready") {
            // Captions arrive ahead of the translated voice.
            const entry = transcriptRef.current?.accept(message);
            if (entry) {
              setTurns(transcriptRef.current.entries);
            }
          } else if (message?.type === "interpreter.cancelled") {
            // Barge-in acknowledgement; playback was already cleared
            // locally the moment the interruption was detected.
          } else if (message?.type === "interpreter.flushed") {
            // Flush acknowledgement; translated chunks arrive separately.
          } else if (message?.type === "interpreter.error") {
            fail("Interpreter unavailable or consultation access denied.");
          } else if (message?.type === "voice.ready") {
            fail("This connection requires streaming translation output.");
          } else {
            current.receive?.(message);
          }
        } catch {
          fail("Interpreter audio could not be processed. Please reconnect.");
        }
      };

      ws.onerror = () => fail("Interpreter connection failed.");
      ws.onclose = () => {
        if (!isCurrent()) return;
        void stopRTLS();
        setRtlsNotice("Interpreter disconnected.");
      };

      // The level reported here is used only to notice an interruption.
      // Utterance boundaries are decided by the backend segmenter,
      // which needs true silence to calibrate its noise floor, so
      // nothing on this side gates on loudness.
      const handleFrame = ({ bytes, rms, chunkMs }) => {
        if (
          !isCurrent() || !current.ready || !current.metadataAccepted ||
          ws.readyState !== WebSocket.OPEN || !micTrack.enabled
        ) return;
        if (ws.bufferedAmount > 512 * 1024) {
          fail("Connection is too slow for live translation. Please reconnect.");
          return;
        }

        const speechPlaying = queue.isActive(ECHO_TAIL_SECONDS);

        current.duck.update({
          translationActive: true,
          translatedSpeechPlaying: speechPlaying,
        });

        const interrupted = current.bargeIn.feed({
          rms,
          chunkMs,
          playbackActive: speechPlaying,
        });

        if (interrupted && ws.readyState === WebSocket.OPEN) {
          // Let the server stop synthesising a turn nobody is
          // listening to any more.
          try {
            ws.send(JSON.stringify({ type: "cancel" }));
          } catch {
            // The uplink below reports a broken socket.
          }
        }

        // The uplink withholds audio while translated speech sounds, so
        // the speaker's own output is not captured and retranslated.
        try {
          current.uplink.pushFrame(bytes);
        } catch {
          fail("Microphone audio could not be sent.");
        }
      };

      current.micCapture = await startMicrophoneCapture({
        context: capture,
        stream: new MediaStream([micTrack]),
        frameSize: CAPTURE_FRAME_SIZE,
        onFrame: handleFrame,
        workletUrl: MIC_WORKLET_URL,
        workletNodeFactory: (ctx, name, options) =>
          new AudioWorkletNode(ctx, name, options),
      });

      if (!isCurrent()) {
        current.micCapture.stop();
        return;
      }
    } catch {
      if (rtlsGenerationRef.current !== generation) return;
      if (current) {
        void stopRTLS();
      } else {
        for (const context of [capture, playback]) {
          if (context && context.state !== "closed") {
            void context.close().catch(() => {});
          }
        }
      }
      setRtlsStatus("error");
      setRtlsNotice("Unable to start translation. Check login, consultation and audio access.");
    }
  }

  async function cleanup() {
    try {
      await stopRTLS();

      callRef.current = null;
      callerRef.current = false;
      setCallState("idle");
      setCallPeer(null);
      setCallReason("");

      // The transcript lives only as long as the consultation.
      transcriptRef.current?.clear();
      transcriptRef.current = null;
      setTurns([]);
      setLatency(null);

      try {
        wsRef.current?.close();
      } catch {}

      wsRef.current = null;

      try {
        pcRef.current?.close();
      } catch {}

      pcRef.current = null;

      if (streamRef.current) {
        streamRef.current
          .getTracks()
          .forEach((t) => {
            try {
              t.stop();
            } catch {}
          });
      }

      streamRef.current = null;

      if (localVideo.current) {
        localVideo.current.srcObject = null;
      }

      if (remoteVideo.current) {
        remoteVideo.current.srcObject = null;
      }

      setStatus("idle");
      setRemote("no-remote");

      setMicOn(false);
      setCamOn(false);
      setMediaNotice("");
    } catch {
      setStatus("idle");
    }
  }

  // =========================================================
  // CONTROLS
  // =========================================================

  function toggleMic() {
    const t =
      streamRef.current?.getAudioTracks?.()[0];

    if (!t) return;

    t.enabled = !t.enabled;

    setMicOn(t.enabled);
  }

  function toggleCam() {
    const t =
      streamRef.current?.getVideoTracks?.()[0];

    if (!t) return;

    t.enabled = !t.enabled;

    setCamOn(t.enabled);
  }

  function playRemote() {
    const element = remoteVideo.current;
    if (!element) return;

    element.play?.().catch((error) => {
      if (error?.name !== "NotAllowedError") return;

      // Some browsers refuse to start sound until the page is clicked.
      // Say so and retry on the next click, instead of leaving the call
      // silently without sound.
      setMediaNotice(
        "Your browser is blocking the other participant's sound. " +
          "Click anywhere on the page to turn it on.",
      );
      window.addEventListener(
        "pointerdown",
        () => {
          element
            .play?.()
            .then(() => setMediaNotice(""))
            .catch(() => {});
        },
        { once: true },
      );
    });
  }

  function attachRemoteStream(stream) {
    if (!stream || !remoteVideo.current) return;

    setRemote("remote-connected");

    // This runs once per arriving track, always with the same stream.
    // Assigning srcObject again restarts the element and can interrupt
    // playback, so only assign when the stream is new.
    if (remoteVideo.current.srcObject !== stream) {
      remoteVideo.current.srcObject = stream;
    }

    // IMPORTANT:
    // remote must NOT be muted
    remoteVideo.current.muted = false;

    playRemote();
  }

  // =========================================================
  // START CALL
  // =========================================================

  async function start() {
    await cleanup();

    setStatus("starting");

    try {
      // The peer connection is replaced after every call, so a new call
      // never inherits the tracks or the half-finished handshake of the
      // previous one.
      let pc = null;
      let peerUsed = false;
      let mediaReady = false;
      const pendingIceCandidates = [];

      // If both participants place the call at the same moment, both
      // make an offer. The doctor steps back so exactly one survives.
      const polite = role === "doctor";

      const ticket = await api.websocketTicket({
        purpose: "signaling",
        consultationId: room,
      });
      const ws = makeSignalWS(room, { ticket });

      wsRef.current = ws;

      function sendSignal(message) {
        try {
          ws.send(JSON.stringify(message));
        } catch {
          // A dead socket is surfaced by the connection state.
        }
      }

      function buildPeer() {
        const next = makePeerConnection((stream) => {
          if (pcRef.current === next) attachRemoteStream(stream);
        });

        next.onconnectionstatechange = () => {
          if (pcRef.current === next) {
            setStatus(next.connectionState || "unknown");
          }
        };

        next.onicecandidate = (ev) => {
          if (ev.candidate && pcRef.current === next) {
            sendSignal({ type: "ice", candidate: ev.candidate });
          }
        };

        pcRef.current = next;
        pc = next;
      }

      function resetPeer() {
        const previous = pc;

        pendingIceCandidates.length = 0;
        peerUsed = false;
        buildPeer();

        try {
          previous?.close();
        } catch {}

        if (remoteVideo.current) {
          remoteVideo.current.srcObject = null;
        }

        setRemote("no-remote");
        setStatus("ready");
      }

      buildPeer();

      ws.addEventListener("close", () => {
        // A close that cleanup() asked for has already cleared wsRef.
        if (wsRef.current === ws && callRef.current) {
          setMediaNotice(
            "The connection to the consultation was lost. " +
              "Leave and join again.",
          );
        }
      });

      async function flushPendingIce() {
        while (
          pc.remoteDescription &&
          pendingIceCandidates.length > 0
        ) {
          const candidate = pendingIceCandidates.shift();

          try {
            await pc.addIceCandidate(candidate);
          } catch (error) {
            console.error("Queued ICE candidate failed", error);
          }
        }
      }

      async function handleOffer(message) {
        // Only answer an offer that belongs to the call in progress. One
        // left over from an earlier call must not be answered.
        if (callRef.current?.state !== "connected") return;

        while (!mediaReady && wsRef.current === ws) {
          await new Promise((resolve) => setTimeout(resolve, 50));
        }
        if (!mediaReady) return;

        const peer = pc;
        const plan = planIncomingOffer({
          signalingState: peer.signalingState,
          polite,
        });
        if (plan === "ignore") return;

        peerUsed = true;

        if (plan === "rollback") {
          await peer.setLocalDescription({ type: "rollback" });
        }

        await peer.setRemoteDescription(message.sdp);
        if (pc !== peer || !streamRef.current) return;

        // Attach local tracks to the accepted offer before answering.
        attachLocalMedia(peer, streamRef.current);

        await flushPendingIce();

        const answer = await peer.createAnswer();

        await peer.setLocalDescription(answer);
        if (pc !== peer) return;

        sendSignal({
          type: "answer",
          sdp: peer.localDescription,
        });
      }

      async function handleAnswer(message) {
        const peer = pc;

        // An answer only means something while our own offer is out.
        if (peer.signalingState !== "have-local-offer") return;

        await peer.setRemoteDescription(message.sdp);
        await flushPendingIce();
      }

      async function handleIce(message) {
        if (pc.remoteDescription) {
          try {
            await pc.addIceCandidate(message.candidate);
          } catch (error) {
            console.error("ICE candidate failed", error);
          }
        } else {
          pendingIceCandidates.push(message.candidate);
          console.log("ICE candidate queued");
        }
      }

      ws.onmessage = async (e) => {
        let msg;

        try {
          msg = JSON.parse(e.data);
        } catch {
          return;
        }
        if (!msg || typeof msg !== "object") return;

        // Ring, answer and hang up are relayed through the same room as
        // the WebRTC handshake, so they are dispatched first.
        callRef.current?.handle(msg);

        try {
          if (msg.type === "offer") await handleOffer(msg);
          else if (msg.type === "answer") await handleAnswer(msg);
          else if (msg.type === "ice") await handleIce(msg);
        } catch (error) {
          console.error("Signaling message failed", msg.type, error);
        }
      };

      // Rejects if the server refuses the socket instead of waiting for
      // an open that will never come.
      await waitForSocketOpen(ws);

      // =====================================================
      // GET USER MEDIA
      // =====================================================

      // A camera that is busy or missing must not take the call down
      // with it: the microphone is what a consultation needs most.
      const { stream, videoError } = await requestUserMedia(
        navigator.mediaDevices,
        {
          video: {
            facingMode: "user",
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30 },
          },

          audio: {
            echoCancellation: true,
            noiseSuppression: false,
            autoGainControl: false,
            channelCount: 1,
            sampleRate: 48000,
          },
        },
      );

      // The consultation may have been left while the browser was
      // asking for permission.
      if (wsRef.current !== ws) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      streamRef.current = stream;

      if (videoError) {
        setMediaNotice(describeVideoUnavailable(videoError));
      }

      if (localVideo.current) {
        localVideo.current.srcObject = stream;

        // IMPORTANT:
        // local preview muted
        localVideo.current.muted = true;

        localVideo.current.volume = 0;

        localVideo.current.play?.().catch(() => {});
      }

      const a = stream.getAudioTracks()[0];
      const v = stream.getVideoTracks()[0];

      setMicOn(a ? a.enabled : false);
      setCamOn(v ? v.enabled : false);

      // Tracks are attached when a call is actually negotiated, on
      // whichever side places it: the caller just before its offer, the
      // answerer when it accepts that offer.
      mediaReady = true;

      // Media negotiation waits for someone to actually place a call.
      // Being in the room only means reachable.
      async function sendOffer() {
        const peer = pc;

        try {
          peerUsed = true;

          attachLocalMedia(peer, streamRef.current, {
            receiveOnlyFallback: true,
          });

          const offer = await peer.createOffer();
          if (pc !== peer || peer.signalingState !== "stable") return;

          await peer.setLocalDescription(offer);
          sendSignal({
            type: "offer",
            sdp: peer.localDescription,
          });
        } catch (error) {
          console.error("Could not start the call media", error);
          setMediaNotice(
            "The call connected but audio and video could not start. " +
              "End the call and try again.",
          );
        }
      }

      callRef.current = createCallSession({
        participantId: role,
        send: sendSignal,
        onStateChange: (next, reason) => {
          setCallState(next);
          setCallReason(reason || "");
          setCallPeer(callRef.current?.peerId || null);

          // Whoever placed the call makes the offer; the other side
          // answers it, which is the existing handshake.
          if (next === "connected" && callerRef.current) {
            void sendOffer();
          }
          if (next === "idle") {
            callerRef.current = false;

            // The call is over, so its media must end too. Keeping the
            // old connection would leave both participants still
            // hearing each other behind the "Ready to call" screen.
            if (peerUsed) resetPeer();
          }
        },
      });

      setStatus("ready");
    } catch (error) {
      console.error("Could not join the consultation", error);
      await cleanup();
      setMediaNotice(describeMediaError(error));
    }
  }

  function placeCall() {
    callerRef.current = true;
    callRef.current?.invite();
  }

  function answerCall() {
    callerRef.current = false;
    callRef.current?.accept();
  }

  function declineCall() {
    callRef.current?.decline();
  }

  function endCall() {
    callRef.current?.hangup();
  }

  // =========================================================
  // LIFECYCLE
  // =========================================================

  useEffect(() => {
    return () => {
      cleanup();
    };
    // Cleanup intentionally captures the mounted call resources once.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // =========================================================
  // UI
  // =========================================================

  useEffect(() => {
    if (!showTranscript) return;
    transcriptEndRef.current?.scrollIntoView({ block: "end" });
  }, [turns, showTranscript]);

  const connectionTone =
    status === "connected"
      ? "good"
      : ["starting", "connecting", "ready"].includes(status)
        ? "warn"
        : status === "idle"
          ? ""
          : "bad";

  const translationTone =
    rtlsStatus === "on"
      ? "good"
      : ["connecting", "waiting"].includes(rtlsStatus)
        ? "warn"
        : rtlsStatus === "error"
          ? "bad"
          : "";

  const otherRole = role === "doctor" ? "patient" : "doctor";
  const otherParty = counterpart || `the ${otherRole}`;
  const inCall = callState === "connected";

  async function leaveConsultation() {
    await cleanup();
    onLeave();
  }

  function saveTranscript(format) {
    // Built from the copy on screen, so this works whether or not the
    // deployment keeps transcripts on the server.
    const file = buildTranscriptFile(
      turns,
      {
        consultationId: room,
        me: profile?.email,
        counterpart,
      },
      format,
    );

    const blob = new Blob([file.content], { type: file.mime });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = file.filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  function renderLobby() {
    return (
      <div className="lobby">
        <h1>{room}</h1>
        <p>
          You are joining as the <strong>{role}</strong>
          {counterpart ? <> , with {counterpart}</> : null}. Your camera
          and microphone are requested when you join.
        </p>

        <label className="field">
          <span className="field__label">I speak</span>
          <select
            className="field__control"
            value={srcLang}
            onChange={(event) => setSrcLang(event.target.value)}
          >
            <option value="ur">Urdu</option>
            <option value="en">English</option>
          </select>
          <p className="field__hint">
            What you say is interpreted into the other participant&apos;s
            language.
          </p>
        </label>

        {mediaNotice && (
          <p className="notice" role="alert">
            {mediaNotice}
          </p>
        )}

        <button
          className="btn btn--primary"
          style={{ width: "100%", justifyContent: "center" }}
          onClick={start}
        >
          Join consultation
        </button>

        <button
          className="btn btn--ghost"
          style={{
            width: "100%",
            justifyContent: "center",
            marginTop: 10,
          }}
          onClick={onLeave}
        >
          Back to consultations
        </button>
      </div>
    );
  }

  function renderCallOverlay() {
    if (callState === "idle" || inCall) return null;

    const incoming = callState === "ringing";
    const who = counterpart || callPeer || otherRole;

    return (
      <div className="overlay" role="dialog" aria-modal="true">
        <div className="call-card">
          <div className="call-card__avatar" aria-hidden="true">
            {who.slice(0, 1).toUpperCase()}
          </div>
          <p className="call-card__who">
            {incoming ? "Incoming call" : "Calling " + who}
          </p>
          <p className="call-card__state">
            {incoming
              ? who + " would like to start the consultation"
              : "Waiting for an answer..."}
          </p>

          <div className="call-card__actions">
            {incoming ? (
              <>
                <button className="btn btn--good" onClick={answerCall}>
                  Answer
                </button>
                <button className="btn btn--danger" onClick={declineCall}>
                  Decline
                </button>
              </>
            ) : (
              <button className="btn btn--danger" onClick={endCall}>
                Cancel
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }

  function renderTurn(turn) {
    const heard = turn.speaker === "me" ? "You said" : "They said";
    const shown = turn.speaker === "me" ? "Sent as" : "Translated";
    const sourceName =
      LANGUAGE_NAMES[turn.sourceLanguage] || turn.sourceLanguage;
    const targetName =
      LANGUAGE_NAMES[turn.targetLanguage] || turn.targetLanguage;

    return (
      <article
        key={turn.id}
        className={turn.speaker === "me" ? "turn turn--me" : "turn"}
      >
        <div className="turn__who">
          {heard} · {sourceName}
        </div>
        <p className="turn__source" dir={direction(turn.sourceLanguage)}>
          {turn.sourceText}
        </p>
        <div className="turn__who">
          {shown} · {targetName}
        </div>
        <p
          className="turn__translated"
          dir={direction(turn.targetLanguage)}
        >
          {turn.translatedText}
        </p>
      </article>
    );
  }

  return (
    <div className="app">
      <header className="app__header">
        <div className="brand">
          <span className="brand__mark">MEDUNO</span>
          <span className="brand__sub">Live interpreter</span>
        </div>

        <div className="app__header-spacer" />

        <div className="status-row">
          <span className="chip">
            <span className="chip__dot" />
            {profile?.name || profile?.email} · {role}
          </span>

          {joined && (
            <span className="chip">
              <span className="chip__dot" />
              {room}
            </span>
          )}
          <span className="chip">
            <span
              className={
                connectionTone
                  ? "chip__dot chip__dot--" + connectionTone
                  : "chip__dot"
              }
            />
            {status === "idle" ? "Not joined" : status}
          </span>
          {joined && (
            <span className="chip">
              <span
                className={
                  remote === "remote-connected"
                    ? "chip__dot chip__dot--good"
                    : "chip__dot"
                }
              />
              {remote === "remote-connected"
                ? "Video received"
                : "No video yet"}
            </span>
          )}

          <span className="chip">
            <span
              className={
                translationTone
                  ? "chip__dot chip__dot--" + translationTone
                  : "chip__dot"
              }
            />
            {rtlsStatus === "on"
              ? "Interpreting"
              : rtlsStatus === "off"
                ? "Interpreter off"
                : rtlsStatus}
          </span>
        </div>
      </header>

      <div className="app__body">
        <main className="stage">
          {!joined ? (
            renderLobby()
          ) : (
            <>
              <div className="video-area">
                <video
                  ref={remoteVideo}
                  className="video-area__remote"
                  autoPlay
                  playsInline
                />
                <video
                  ref={localVideo}
                  className="video-area__local"
                  autoPlay
                  playsInline
                  muted
                />

                {!inCall && (
                  <div className="video-area__placeholder">
                    <h2>
                      {callState === "idle"
                        ? "Ready to call " + otherParty
                        : "Connecting..."}
                    </h2>
                    <p>
                      {callReason ||
                        "You are reachable in this consultation. Place" +
                          " the call once " +
                          otherParty +
                          " has joined."}
                    </p>
                    {callState === "idle" && (
                      <button
                        className="btn btn--primary"
                        onClick={placeCall}
                      >
                        Call {otherParty}
                      </button>
                    )}
                  </div>
                )}

                {renderCallOverlay()}
              </div>

              {mediaNotice && (
                <p className="notice" role="status" aria-live="polite">
                  {mediaNotice}
                </p>
              )}

              {rtlsNotice && (
                <p className="notice" role="status" aria-live="polite">
                  {rtlsNotice}
                </p>
              )}

              <div className="controls">
                <button
                  className={micOn ? "btn" : "btn btn--ghost"}
                  onClick={toggleMic}
                  disabled={!streamRef.current}
                >
                  {micOn ? "Mute" : "Unmute"}
                </button>

                <button
                  className={camOn ? "btn" : "btn btn--ghost"}
                  onClick={toggleCam}
                  disabled={!streamRef.current}
                >
                  {camOn ? "Camera on" : "Camera off"}
                </button>

                <button
                  className={translating ? "btn btn--on" : "btn"}
                  onClick={translating ? stopRTLS : startRTLS}
                  disabled={!streamRef.current}
                >
                  {translating ? "Stop interpreting" : "Start interpreting"}
                </button>

                <button
                  className={
                    showTranscript ? "btn btn--on" : "btn btn--ghost"
                  }
                  onClick={() => setShowTranscript((on) => !on)}
                  aria-pressed={showTranscript}
                >
                  Transcript {showTranscript ? "on" : "off"}
                </button>

                {inCall ? (
                  <button className="btn btn--danger" onClick={endCall}>
                    End call
                  </button>
                ) : (
                  <button
                    className="btn btn--ghost"
                    onClick={leaveConsultation}
                  >
                    Leave consultation
                  </button>
                )}
              </div>

              <div className="settings">
                <label className="field">
                  <span className="field__label">I speak</span>
                  <select
                    className="field__control"
                    disabled={translating}
                    value={srcLang}
                    onChange={(event) => setSrcLang(event.target.value)}
                  >
                    <option value="ur">Urdu</option>
                    <option value="en">English</option>
                  </select>
                </label>

                <label className="field">
                  <span className="field__label">Audio buffer (ms)</span>
                  <input
                    className="field__control"
                    type="number"
                    min="0"
                    step="20"
                    disabled={translating}
                    value={jitterMs}
                    onChange={(event) =>
                      setJitterMs(Number(event.target.value || 0))
                    }
                  />
                </label>

                <button
                  className="btn btn--ghost"
                  onClick={() => stopPlaybackHard("manual")}
                >
                  Clear audio queue
                </button>

                {latency && (
                  <div className="latency">
                    <span className="latency__total">
                      {latency.totalMs === null
                        ? "Measuring..."
                        : latency.totalMs + " ms"}
                    </span>
                    <span className="latency__parts">
                      <span className="latency__part">
                        endpointing <b>{latency.endpointingMs}</b>
                      </span>
                      <span className="latency__part">
                        pipeline <b>{latency.pipelineMs}</b>
                      </span>
                      <span className="latency__part">
                        network{" "}
                        <b>
                          {latency.transportMs === null
                            ? "?"
                            : latency.transportMs}
                        </b>
                      </span>
                      <span className="latency__part">
                        playback{" "}
                        <b>
                          {latency.playbackMs === null
                            ? "?"
                            : latency.playbackMs}
                        </b>
                      </span>
                    </span>
                  </div>
                )}
              </div>
            </>
          )}
        </main>

        {joined && showTranscript && (
          <aside className="panel" aria-label="Consultation transcript">
            <div className="panel__header">
              <span className="panel__title">Transcript</span>

              <button
                className="btn btn--ghost"
                style={{ padding: "6px 10px" }}
                onClick={() => saveTranscript("text")}
                disabled={turns.length === 0}
                title="Download as a readable text file"
              >
                Save
              </button>

              <button
                className="btn btn--ghost"
                style={{ padding: "6px 10px" }}
                onClick={() => saveTranscript("json")}
                disabled={turns.length === 0}
                title="Download as JSON for another system"
              >
                JSON
              </button>

              <button
                className="btn btn--ghost"
                style={{ padding: "6px 10px" }}
                onClick={() => setShowTranscript(false)}
              >
                Hide
              </button>
            </div>

            <div className="panel__body">
              {turns.length === 0 ? (
                <p className="panel__empty">
                  What each of you says appears here, in both languages,
                  as soon as it is understood.
                </p>
              ) : (
                <>
                  {turns.map(renderTurn)}
                  <div ref={transcriptEndRef} />
                </>
              )}
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
