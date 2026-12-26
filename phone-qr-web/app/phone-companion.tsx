"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type LinkState = "checking" | "connected" | "error";

function encodeWav16k(chunks: Int16Array[]): Blob {
  const totalSamples = chunks.reduce((sum, c) => sum + c.length, 0);
  const buffer = new ArrayBuffer(44 + totalSamples * 2);
  const view = new DataView(buffer);
  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i += 1) view.setUint8(offset + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + totalSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, totalSamples * 2, true);
  let offset = 44;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i += 1) {
      view.setInt16(offset, chunk[i], true);
      offset += 2;
    }
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export default function PhoneCompanion() {
  const [linkState, setLinkState] = useState<LinkState>("checking");
  const [linkLabel, setLinkLabel] = useState("Checking connection");
  const [route, setRoute] = useState("Waiting");
  const [status, setStatus] = useState("Scan the QR code in Mallige on your PC.");
  const [text, setText] = useState("");
  const [audioSeconds, setAudioSeconds] = useState(0);
  const [recording, setRecording] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [localMode, setLocalMode] = useState(false);
  const [standaloneMode, setStandaloneMode] = useState(false);
  const [webMode, setWebMode] = useState<"casual" | "formal" | "kanglish">("casual");
  const [copiedTranscript, setCopiedTranscript] = useState(false);
  const [renderAsrReady, setRenderAsrReady] = useState(false);
  const [contributeOpen, setContributeOpen] = useState(false);
  const [consentRights, setConsentRights] = useState(false);
  const [consentLicense, setConsentLicense] = useState(false);
  const [dialectTag, setDialectTag] = useState("");
  const [contributeStatus, setContributeStatus] = useState("");
  const socketRef = useRef<WebSocket | null>(null);
  const lastSentRef = useRef("");
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const gainRef = useRef<GainNode | null>(null);
  const recordingRef = useRef(false);
  const timeoutRef = useRef<number | null>(null);
  const resampleCarryRef = useRef(new Float32Array(0));
  const sourceCursorRef = useRef(0);
  const audioSamplesRef = useRef(0);
  const recordedChunksRef = useRef<Int16Array[]>([]);

  useEffect(() => {
    void fetch("/api/transcribe")
      .then((res) => (res.ok ? res.json() : { configured: false }))
      .then((data) => setRenderAsrReady(Boolean(data?.configured)))
      .catch(() => setRenderAsrReady(false));
  }, []);

  const sendRelayData = useCallback((dataType: "json" | "binary", data: unknown) => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return false;
    if (dataType === "binary") socket.send(data as ArrayBuffer);
    else socket.send(JSON.stringify(data));
    return true;
  }, []);

  const sendControl = useCallback((data: Record<string, unknown>) => sendRelayData("json", data), [sendRelayData]);

  const connect = useCallback(async () => {
    const params = new URLSearchParams(window.location.search);
    const sessionId = params.get("s") || "";
    const pairCode = new URLSearchParams(window.location.hash.slice(1)).get("p") || "";
    const localToken = params.get("token") || "";
    if (sessionId && pairCode) {
      setLocalMode(false);
      setRoute("Internet relay");
      try {
        const response = await fetch("/api/negotiate", {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: `Bearer ${pairCode}` },
          body: JSON.stringify({ sessionId, client: "phone" }),
          cache: "no-store",
          credentials: "omit",
        });
        if (!response.ok) throw new Error(response.status === 401 ? "This QR session expired. Scan a new code from your PC." : "Could not open the secure PC session.");
        const payload = await response.json();
        if (typeof payload.relayUrl !== "string" || typeof payload.token !== "string") throw new Error("The relay returned an incomplete session.");
        const socket = new WebSocket(payload.relayUrl);
        socket.binaryType = "arraybuffer";
        socketRef.current = socket;
        socket.addEventListener("open", () => socket.send(JSON.stringify({ type: "auth", token: payload.token })));
        socket.addEventListener("message", (event) => {
          if (typeof event.data !== "string") return;
          let message: Record<string, any>;
          try { message = JSON.parse(event.data); } catch { return; }
          if (message.type === "ready" && message.role === "phone") {
            setLinkState("connected");
            setLinkLabel("PC connected");
            setStatus("Speak or type. Mallige runs the same ONNX model on your PC.");
            history.replaceState(null, "", `${location.pathname}${location.search}`);
            return;
          }
          if (message.type === "peer_state" && message.role === "desktop" && message.connected === false) {
            setLinkState("error"); setLinkLabel("PC disconnected"); setStatus("The PC connection closed. Scan a new QR code from Mallige.");
          } else if (message.type === "transcription" && typeof message.text === "string") {
            setTranscript(message.text);
            setStatus(message.text ? "Mallige typed the transcription on your PC." : "No speech was recognized. Try again.");
          } else if (message.type === "audio_error" && typeof message.message === "string") {
            setStatus(message.message);
          } else if (message.type === "error" && typeof message.message === "string") {
            setLinkState("error"); setLinkLabel("Relay unavailable"); setStatus(message.message);
          }
        });
        socket.addEventListener("close", () => {
          setLinkState("error"); setLinkLabel("Link closed"); setStatus("The PC connection closed. Scan its QR code again.");
        });
        socket.addEventListener("error", () => {
          setLinkState("error"); setLinkLabel("Connection failed"); setStatus("Could not reach the relay. Check the network and scan again.");
        });
      } catch (error) {
        setLinkState("error"); setLinkLabel("Offline"); setStatus(error instanceof Error ? error.message : "Could not connect to the PC.");
      }
      return;
    }
    if (localToken) {
      setLocalMode(true);
      setRoute("Same Wi-Fi");
      const socket = new WebSocket(`${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/ws?token=${encodeURIComponent(localToken)}`);
      socketRef.current = socket;
      socket.addEventListener("open", () => {
        setLinkState("connected"); setLinkLabel("PC connected"); setStatus("Local link ready. Text and audio stay on your Wi-Fi and PC.");
        if (lastSentRef.current) socket.send(JSON.stringify({ type: "edit", start: 0, deleteCount: 0, insert: lastSentRef.current }));
      });
      socket.addEventListener("message", (event) => {
        if (typeof event.data !== "string") return;
        try {
          const message = JSON.parse(event.data);
          if (message.type === "mode_sync" || message.type === "mode") setStatus(`PC typing mode: ${message.mode === "nudi" ? "Nudi" : "Unicode"}.`);
          if (message.type === "audio_result" && typeof message.text === "string") setTranscript(message.text);
          if (message.type === "audio_error" && typeof message.message === "string") setStatus(message.message);
        } catch { /* Ignore malformed socket messages. */ }
      });
      socket.addEventListener("close", () => { setLinkState("error"); setLinkLabel("Disconnected"); setStatus("The PC link closed. Reopen the QR code."); });
      socket.addEventListener("error", () => { setLinkState("error"); setLinkLabel("Link unavailable"); setStatus("Check that your phone and PC are on the same Wi-Fi."); });
      return;
    }
    setStandaloneMode(true);
    setLinkState("connected");
    setLinkLabel("Web Transcriber");
    setRoute("Standalone");
    setStatus("Speak or upload audio/video to transcribe into Kannada. Pair via QR for PC typing.");
  }, []);

  useEffect(() => {
    void connect();
    return () => {
      if (timeoutRef.current) window.clearTimeout(timeoutRef.current);
      socketRef.current?.close();
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
      void audioContextRef.current?.close();
    };
  }, [connect]);

  function splitGraphemes(input: string): string[] {
    if (typeof Intl !== "undefined" && "Segmenter" in Intl) {
      const seg = new Intl.Segmenter("kn", { granularity: "grapheme" });
      return Array.from(seg.segment(input), (s) => s.segment);
    }
    return Array.from(input);
  }

  function sendEdit(nextText: string) {
    if (linkState !== "connected") return;
    const before = splitGraphemes(lastSentRef.current);
    const after = splitGraphemes(nextText);
    let prefix = 0;
    while (prefix < before.length && prefix < after.length && before[prefix] === after[prefix]) prefix += 1;
    let suffix = 0;
    while (suffix < before.length - prefix && suffix < after.length - prefix && before.at(-1 - suffix) === after.at(-1 - suffix)) suffix += 1;
    const deleteCount = before.length - prefix - suffix;
    const insert = after.slice(prefix, after.length - suffix).join("");
    if (!deleteCount && !insert) return;
    if (localMode) {
      if (socketRef.current?.readyState !== WebSocket.OPEN) return;
      socketRef.current.send(JSON.stringify({ type: "edit", start: prefix, deleteCount, insert }));
    } else {
      if (sendControl({ type: "text_edit", start: prefix, deleteCount, insert })) {
        lastSentRef.current = nextText;
      } else return;
    }
    lastSentRef.current = nextText;
  }

  function resamplePcm(input: Float32Array, sourceRate: number) {
    const joined = new Float32Array(resampleCarryRef.current.length + input.length);
    joined.set(resampleCarryRef.current); joined.set(input, resampleCarryRef.current.length);
    const output: number[] = [];
    const ratio = sourceRate / 16000;
    let cursor = sourceCursorRef.current;
    while (cursor + 1 < joined.length) {
      const left = Math.floor(cursor); const fraction = cursor - left;
      output.push(joined[left] + (joined[left + 1] - joined[left]) * fraction);
      cursor += ratio;
    }
    const consumed = Math.floor(cursor);
    resampleCarryRef.current = joined.slice(consumed); sourceCursorRef.current = cursor - consumed;
    const pcm = new Int16Array(output.length);
    for (let i = 0; i < output.length; i += 1) {
      const value = Math.max(-1, Math.min(1, output[i]));
      pcm[i] = value < 0 ? Math.round(value * 32768) : Math.round(value * 32767);
    }
    return pcm;
  }

  function sendAudio(pcm: Int16Array) {
    if (!pcm.length) return;
    if (!localMode && renderAsrReady) {
      recordedChunksRef.current.push(pcm);
    } else if (localMode) {
      if (socketRef.current?.readyState === WebSocket.OPEN) socketRef.current.send(pcm.buffer);
    } else {
      sendRelayData("binary", pcm.buffer);
    }
    audioSamplesRef.current += pcm.length;
    setAudioSeconds(Math.floor(audioSamplesRef.current / 16000));
  }

  async function stopRecording(sendEnd = true) {
    if (!recordingRef.current) return;
    recordingRef.current = false; setRecording(false);
    if (timeoutRef.current) window.clearTimeout(timeoutRef.current);
    timeoutRef.current = null;
    if (processorRef.current) { processorRef.current.onaudioprocess = null; processorRef.current.disconnect(); processorRef.current = null; }
    if (gainRef.current) { gainRef.current.disconnect(); gainRef.current = null; }
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop()); mediaStreamRef.current = null;
    await audioContextRef.current?.close().catch(() => {}); audioContextRef.current = null;
    if (!sendEnd) return;

    if (standaloneMode || (!localMode && renderAsrReady)) {
      const chunks = recordedChunksRef.current;
      recordedChunksRef.current = [];
      if (chunks.length === 0) {
        setStatus("No speech was captured.");
        return;
      }
      setStatus("Transcribing…");
      try {
        const wav = encodeWav16k(chunks);
        const res = await fetch(`/api/transcribe?mode=${webMode}`, {
          method: "POST",
          headers: { "Content-Type": "audio/wav" },
          body: wav,
        });
        const payload = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(payload.error || "Transcription service unavailable.");
        const spoken = typeof payload.text === "string" ? payload.text.trim() : "";
        if (!spoken) {
          setStatus("No speech was detected.");
          return;
        }
        setTranscript(spoken);
        setText((prev) => (prev ? `${prev} ${spoken}` : spoken));
        if (standaloneMode) {
          setStatus("Transcribed.");
        } else {
          const sent = sendControl({ type: "text_edit", start: 0, deleteCount: 0, insert: `${spoken} ` });
          setStatus(sent ? "Typed on your PC." : "PC relay disconnected — transcribed on phone only.");
        }
      } catch (err) {
        setStatus(err instanceof Error ? err.message : "Transcription service unavailable.");
      }
      return;
    }

    if (localMode) socketRef.current?.send(JSON.stringify({ type: "audio_end" }));
    else sendControl({ type: "audio_end" });
    setStatus("Transcribing on your PC…");
  }

  async function startRecording() {
    if (recordingRef.current) return;
    if (!navigator.mediaDevices?.getUserMedia) { setStatus("Open the secure QR page in a current phone browser to use its microphone."); return; }
    recordingRef.current = true;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true }, video: false });
      mediaStreamRef.current = stream;
      const context = new AudioContext(); audioContextRef.current = context;
      if (context.state === "suspended") await context.resume();
      const source = context.createMediaStreamSource(stream);
      const processor = context.createScriptProcessor(4096, 1, 1); processorRef.current = processor;
      const gain = context.createGain(); gain.gain.value = 0; gainRef.current = gain;
      resampleCarryRef.current = new Float32Array(0); sourceCursorRef.current = 0; audioSamplesRef.current = 0; setAudioSeconds(0);
      recordedChunksRef.current = [];
      processor.onaudioprocess = (event) => { if (recordingRef.current) sendAudio(resamplePcm(event.inputBuffer.getChannelData(0), context.sampleRate)); };
      source.connect(processor); processor.connect(gain); gain.connect(context.destination);
      if (!standaloneMode && (localMode || !renderAsrReady)) {
        const started = localMode
          ? (socketRef.current?.readyState === WebSocket.OPEN && (socketRef.current.send(JSON.stringify({ type: "audio_start", mode: "casual" })), true))
          : sendControl({ type: "audio_start", mode: "casual", sampleRate: 16000 });
        if (!started) throw new Error("The PC link closed before recording started.");
      }
      recordingRef.current = true; setRecording(true); setTranscript(""); setStatus(standaloneMode || (!localMode && renderAsrReady) ? "Listening… (Web ASR)" : "Listening…");
      timeoutRef.current = window.setTimeout(() => void stopRecording(true), 30_000);
    } catch (error) {
      await stopRecording(false);
      setStatus(error instanceof Error ? error.message : "Microphone access failed. Check phone permissions.");
    }
  }

  async function handleMediaUpload(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    if (file.size > 50 * 1024 * 1024) {
      setStatus("File must be 50 MB or smaller.");
      return;
    }
    setStatus(`Preparing ${file.name}…`);
    try {
      const arrayBuf = await file.arrayBuffer();
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) {
        throw new Error("Browser audio decoding is unavailable.");
      }
      const ctx = new AudioCtx();
      let decoded: AudioBuffer;
      try {
        decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
      } finally {
        await ctx.close().catch(() => {});
      }
      const channelCount = decoded.numberOfChannels;
      const mono = new Float32Array(decoded.length);
      for (let ch = 0; ch < channelCount; ch += 1) {
        const data = decoded.getChannelData(ch);
        for (let i = 0; i < decoded.length; i += 1) {
          mono[i] += data[i] / channelCount;
        }
      }
      const resampled = new Int16Array(Math.floor((mono.length * 16000) / decoded.sampleRate));
      const ratio = decoded.sampleRate / 16000;
      for (let i = 0; i < resampled.length; i += 1) {
        const idx = Math.min(mono.length - 1, Math.floor(i * ratio));
        const sample = Math.max(-1, Math.min(1, mono[idx]));
        resampled[i] = sample < 0 ? sample * 32768 : sample * 32767;
      }
      const wav = encodeWav16k([resampled]);
      if (wav.size > 3 * 1024 * 1024) {
        setStatus("Decoded clip exceeds 90s (3 MB) web transcription limit.");
        return;
      }
      setStatus(`Transcribing ${file.name}…`);
      const res = await fetch(`/api/transcribe?mode=${webMode}`, {
        method: "POST",
        headers: { "Content-Type": "audio/wav" },
        body: wav,
      });
      const payload = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(payload.error || "Transcription service unavailable.");
      const spoken = typeof payload.text === "string" ? payload.text.trim() : "";
      if (!spoken) {
        setStatus("No speech was detected in that file.");
        return;
      }
      setTranscript(spoken);
      setText((prev) => (prev ? `${prev} ${spoken}` : spoken));
      setStatus("Transcribed.");
    } catch (err) {
      setStatus(err instanceof Error ? err.message : "Could not decode or transcribe that media file.");
    }
  }

  const formatDuration = (seconds: number) => `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;

  return (
    <main className="phone-page">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Mallige phone companion">
          <span className="brand-mark" aria-hidden="true">ಮ</span>
          <span><strong>ಮಲ್ಲಿಗೆ</strong><small>{route}</small></span>
        </a>
        <div className={`connection connection-${linkState}`} role="status" aria-live="polite"><i />{linkLabel}</div>
      </header>

      <section className="hero">
        <p className="kicker">{standaloneMode ? "Web · Kannada Voice & Media" : !localMode && renderAsrReady ? "Online · Render ASR → PC" : "Phone Mic → PC"}</p>
        <h1>ಮಾತನಾಡಿ.</h1>
        <div className={`voice-orb ${recording ? "is-recording" : ""}`}>
          <div className="orb-rings" aria-hidden="true"><span /><span /></div>
          <button className="mic-button" type="button" onClick={() => recording ? void stopRecording() : void startRecording()} disabled={linkState !== "connected"} aria-pressed={recording} aria-label={recording ? "Stop recording" : "Start speaking"}>
            {recording ? <span className="stop-icon" /> : <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="2.5" width="6" height="12" rx="3" /><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3.5M9 21.5h6" /></svg>}
          </button>
        </div>
        <p className="status-copy" data-error={linkState === "error"}>{recording ? `Listening · ${formatDuration(audioSeconds)}` : status}</p>
        {standaloneMode && (
          <div className="mode-row">
            {(["casual", "formal", "kanglish"] as const).map((m) => (
              <button
                key={m}
                type="button"
                className={`mode-pill ${webMode === m ? "is-active" : ""}`}
                onClick={() => setWebMode(m)}
              >
                {m === "casual" ? "Casual" : m === "formal" ? "Formal" : "Kanglish"}
              </button>
            ))}
            <label className="upload-pill">
              Upload audio or video
              <input type="file" accept="audio/*,video/*" onChange={(e) => void handleMediaUpload(e)} hidden />
            </label>
          </div>
        )}
        {transcript && (
          <div className="transcript-actions">
            <p className="transcript" aria-live="polite">{transcript}</p>
            <button
              type="button"
              className="copy-btn"
              onClick={() => {
                void navigator.clipboard?.writeText(transcript).then(() => {
                  setCopiedTranscript(true);
                  window.setTimeout(() => setCopiedTranscript(false), 1500);
                });
              }}
            >
              {copiedTranscript ? "Copied" : "Copy transcript"}
            </button>
          </div>
        )}
        {standaloneMode && transcript && (
          <div className="contrib-box">
            <button type="button" className="contrib-toggle" onClick={() => setContributeOpen((v) => !v)}>
              {contributeOpen ? "Hide contribution options" : "Contribute this clip (optional, CC-BY-4.0)"}
            </button>
            {contributeOpen && (
              <div className="contrib-panel">
                <label><input type="checkbox" checked={consentRights} onChange={(e) => setConsentRights(e.target.checked)} /> I own the rights or have permission from all speakers.</label>
                <label><input type="checkbox" checked={consentLicense} onChange={(e) => setConsentLicense(e.target.checked)} /> I license this recording and transcript under CC-BY-4.0.</label>
                <input type="text" maxLength={32} value={dialectTag} onChange={(e) => setDialectTag(e.target.value)} placeholder="Optional dialect (e.g. mysuru, north-karnataka)" />
                <button
                  type="button"
                  disabled={!consentRights || !consentLicense}
                  onClick={() => setContributeStatus("Contribution gate verified locally (PII/NER scrubber endpoint pending v0.4).")}
                >
                  Submit opt-in clip
                </button>
                {contributeStatus && <small>{contributeStatus}</small>}
              </div>
            )}
          </div>
        )}
      </section>

      <section className="composer-section">
        <textarea value={text} onChange={(event) => { setText(event.target.value); sendEdit(event.target.value); }} placeholder="ಇಲ್ಲಿ ಕನ್ನಡದಲ್ಲಿ ಟೈಪ್ ಮಾಡಿ…" aria-label="Type Kannada text to send to your PC" />
        <div className="composer-foot"><span>{Array.from(text).length} chars</span><span>Live to PC</span></div>
      </section>

      <footer className="privacy-line">No PC mic or Bluetooth needed · {route}</footer>
    </main>
  );
}
