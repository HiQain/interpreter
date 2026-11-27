// STUN alone is enough on a home network, but two people behind different
// mobile or office networks usually cannot reach each other directly: the
// call "connects" and then carries no audio or video. A TURN server
// relays the media for them. It is optional and off until configured:
//
//   VITE_TURN_URL=turn:turn.example.com:3478
//   VITE_TURN_USERNAME=...
//   VITE_TURN_CREDENTIAL=...
export function buildIceServers(env = import.meta.env ?? {}) {
  const servers = [
    {
      urls: [
        "stun:stun.l.google.com:19302",
        "stun:stun1.l.google.com:19302",
      ],
    },
  ];

  const turnUrl = env.VITE_TURN_URL;
  if (typeof turnUrl === "string" && turnUrl.trim()) {
    servers.push({
      urls: turnUrl
        .split(",")
        .map((url) => url.trim())
        .filter(Boolean),
      username: env.VITE_TURN_USERNAME || undefined,
      credential: env.VITE_TURN_CREDENTIAL || undefined,
    });
  }

  return servers;
}

export const RTC_CONFIG = {
  sdpSemantics: "unified-plan",

  iceServers: buildIceServers(),

  iceCandidatePoolSize: 10,
};

export function makePeerConnection(
  onRemoteStream
) {
  const pc = new RTCPeerConnection(
    RTC_CONFIG
  );

  // =====================================================
  // CONNECTION DEBUG
  // =====================================================

  pc.onconnectionstatechange = () => {
    console.log(
      "PC connectionState:",
      pc.connectionState
    );

    if (
      pc.connectionState === "failed"
    ) {
      console.warn(
        "PeerConnection FAILED"
      );
    }

    if (
      pc.connectionState ===
      "disconnected"
    ) {
      console.warn(
        "PeerConnection disconnected"
      );
    }
  };

  pc.oniceconnectionstatechange =
    () => {
      console.log(
        "ICE state:",
        pc.iceConnectionState
      );

      if (
        pc.iceConnectionState ===
        "failed"
      ) {
        try {
          console.log(
            "Restarting ICE..."
          );

          pc.restartIce();
        } catch (e) {
          console.error(
            "ICE restart failed",
            e
          );
        }
      }
    };

  pc.onicegatheringstatechange =
    () => {
      console.log(
        "ICE gathering:",
        pc.iceGatheringState
      );
    };

  pc.onsignalingstatechange = () => {
    console.log(
      "Signaling state:",
      pc.signalingState
    );
  };

  // =====================================================
  // REMOTE STREAM HANDLING
  // =====================================================

  let remoteStream =
    new MediaStream();

  let addedTrackIds = new Set();

  pc.ontrack = (ev) => {
    try {
      const track = ev.track;

      if (!track) return;

      console.log(
        "Remote track:",
        track.kind
      );

      // duplicate prevention
      if (
        addedTrackIds.has(track.id)
      ) {
        return;
      }

      addedTrackIds.add(track.id);

      remoteStream.addTrack(track);

      if (onRemoteStream) {
        onRemoteStream(
          remoteStream
        );
      }

      track.onended = () => {
        console.log(
          "Track ended:",
          track.kind
        );

        try {
          remoteStream.removeTrack(
            track
          );
        } catch {}
      };

      track.onmute = () => {
        console.log(
          "Track muted:",
          track.kind
        );
      };

      track.onunmute = () => {
        console.log(
          "Track unmuted:",
          track.kind
        );
      };
    } catch (e) {
      console.error(
        "ontrack error",
        e
      );
    }
  };

  // =====================================================
  // TRANSCEIVERS
  // =====================================================

  // Call setup uses addTrack(track, stream) to create media senders.

  return pc;
}
