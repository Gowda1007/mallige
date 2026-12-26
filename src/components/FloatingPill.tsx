import type React from "react";
import type { AsrStatus, PillAnim, PillIntensity } from "../types/app";

export interface FloatingPillProps {
  pillAnim: PillAnim;
  pillIntensity: PillIntensity;
  pillPinned: boolean;
  pcListening: boolean;
  typingPulse: boolean;
  asrBusy: boolean;
  audioLevel: number;
  clients: number;
  liveTranscript: string;
  asrStatus: AsrStatus | null;
  fsmState?: string;
  canUndo?: boolean;
  labels: {
    pillTyping: string;
    pillListening: string;
    pillPhoneLive: string;
    pillReady: string;
  };
  onStartDrag: (e: React.MouseEvent<HTMLElement>) => void;
  onExpandSettings: () => void;
  onCycleAnim: (next: PillAnim) => void;
  onToggleMic: () => void;
  onTogglePin: () => void;
  onUndo?: () => void;
  dragOriginRef: React.MutableRefObject<{ x: number; y: number } | null>;
}

export function FloatingPill({
  pillAnim,
  pillIntensity,
  pillPinned,
  pcListening,
  typingPulse,
  asrBusy,
  audioLevel,
  clients,
  liveTranscript,
  asrStatus,
  fsmState,
  canUndo,
  labels,
  onStartDrag,
  onExpandSettings,
  onCycleAnim,
  onToggleMic,
  onTogglePin,
  onUndo,
  dragOriginRef,
}: FloatingPillProps) {
  const amp = pillIntensity === "gentle" ? 0.65 : pillIntensity === "vivid" ? 1.45 : 1;
  const scale = typingPulse ? 1 + 0.22 * amp : 1 + audioLevel * 0.28 * amp;
  const haloScale = typingPulse ? 1 + 0.35 * amp : 1 + audioLevel * 0.42 * amp;
  const nextAnim: PillAnim =
    pillAnim === "flower" ? "waves" : pillAnim === "waves" ? "halo" : "flower";
  const liveSnippet = liveTranscript.trim();
  const isTranscribing = asrBusy || fsmState === "transcribing";
  const statusText = isTranscribing
    ? labels.pillTyping
    : pcListening && liveSnippet
      ? liveSnippet.length > 26
        ? `…${liveSnippet.slice(-26)}`
        : liveSnippet
      : typingPulse
        ? labels.pillTyping
        : pcListening
          ? fsmState === "listening_hold"
            ? "Hold…"
            : fsmState === "listening_toggle"
              ? "Tap · Locked"
              : labels.pillListening
          : clients > 0
            ? labels.pillPhoneLive
            : labels.pillReady;

  return (
    <main
      className={`pill-shell ${pcListening ? "is-listening" : ""} ${typingPulse ? "is-typing" : ""} ${isTranscribing ? "is-transcribing" : ""}`}
      data-tauri-drag-region
      onMouseDown={(e) => {
        dragOriginRef.current = { x: e.clientX, y: e.clientY };
        onStartDrag(e);
      }}
      onClick={(e) => {
        const el = e.target as HTMLElement | null;
        if (el?.closest("button, a, input, select, textarea, label")) return;
        const origin = dragOriginRef.current;
        dragOriginRef.current = null;
        if (origin && Math.hypot(e.clientX - origin.x, e.clientY - origin.y) > 5) return;
        onExpandSettings();
      }}
      title="Click to open Settings · Drag to move"
    >
      <button
        type="button"
        className="pill-anim-btn"
        onClick={() => onCycleAnim(nextAnim)}
        title="Click to cycle Mallige Bloom / Mallige + Waves / Mallige Halo"
      >
        <span className="pill-logo-badge">
          {pillAnim === "halo" && (
            <span
              className={`pill-halo ${typingPulse ? "is-typing" : ""}`}
              style={{ transform: `scale(${haloScale.toFixed(2)})` }}
              aria-hidden="true"
            />
          )}
          <svg
            className={`mallige-svg ${typingPulse ? "is-typing" : ""}`}
            width="20"
            height="20"
            viewBox="0 0 32 32"
            style={
              pillAnim === "flower"
                ? {
                    transform: `scale(${scale.toFixed(2)}) rotate(${
                      typingPulse
                        ? Math.round(20 * amp)
                        : Math.round(audioLevel * 14 * amp)
                    }deg)`,
                  }
                : {
                    transform: `scale(${typingPulse ? (1 + 0.12 * amp).toFixed(2) : "1"})`,
                  }
            }
            aria-hidden="true"
          >
            {[0, 51, 102, 153, 204, 255, 306].map((deg) => (
              <ellipse
                key={deg}
                cx="16"
                cy="7.5"
                rx="3.2"
                ry="6.2"
                fill={typingPulse ? "#fef08a" : "var(--logo-petal)"}
                opacity="0.95"
                transform={`rotate(${deg} 16 16)`}
              />
            ))}
            <circle
              cx="16"
              cy="16"
              r="3.6"
              fill={typingPulse ? "#f59e0b" : "var(--logo-center)"}
            />
          </svg>
        </span>
        {pillAnim === "waves" && (
          <span className={`wave-bars ${typingPulse ? "is-typing" : ""}`} aria-hidden="true">
            {[0.45, 0.9, 1.0, 0.7].map((w, idx) => {
              const active = typingPulse
                ? 0.85
                : pcListening
                  ? Math.max(0.25, audioLevel)
                  : clients > 0
                    ? 0.45
                    : 0.2;
              const px = Math.round(4 + w * active * 12 * amp);
              return <i key={idx} style={{ height: `${Math.min(18, px)}px` }} />;
            })}
          </span>
        )}
      </button>
      <span
        className={`pill-dot ${asrStatus?.asrReady ? "is-ready" : ""}`}
        title={asrStatus?.asrReady ? "Offline ASR ready" : "ASR loading"}
      />
      <span className="pill-state" data-tauri-drag-region>
        {statusText}
      </span>
      <button
        type="button"
        className={`pill-btn ${pcListening ? "is-active" : ""}`}
        onClick={onToggleMic}
        title={pcListening ? "Stop listening" : "Start listening"}
      >
        {pcListening ? "⏹" : "🎙"}
      </button>
      {canUndo && onUndo && (
        <button
          type="button"
          className="pill-btn"
          onClick={onUndo}
          title="Undo last dictation (15s)"
        >
          ↩
        </button>
      )}
      <button
        type="button"
        className={`pill-btn ${pillPinned ? "is-pinned" : ""}`}
        onClick={onTogglePin}
        title={
          pillPinned
            ? "Pinned (click to auto-hide when idle)"
            : "Auto-hides when idle (click to pin)"
        }
      >
        📌
      </button>
    </main>
  );
}
