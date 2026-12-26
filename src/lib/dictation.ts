import type { DictationPhase } from "../types/app";

const KANGLISH_PREVIEW_MAP: ReadonlyArray<readonly [string, string]> = [
  ["ಫ್ಲಿಪ್ಕಾರ್ಟ್", "Flipkart"],
  ["ಅಮೆಜಾನ್", "Amazon"],
  ["ಅಮೆಝಾನ್", "Amazon"],
  ["ಟಿಕ್ ಟಾಕ್", "TikTok"],
  ["ಮೀಟಿಂಗ್", "meeting"],
  ["ಮೆಸೇಜ್", "message"],
  ["ಆಫೀಸ್", "office"],
  ["ಪ್ರಾಜೆಕ್ಟ್", "project"],
  ["ಡೆಡ್ಲೈನ್", "deadline"],
];

export function formatPillStatusLabel(phase: DictationPhase, isKn: boolean): string {
  switch (phase) {
    case "listening":
      return isKn ? "ಕೇಳುತ್ತಿದೆ..." : "Listening...";
    case "transcribing":
      return isKn ? "ಪರಿವರ್ತಿಸುತ್ತಿದೆ..." : "Transcribing...";
    case "pasting":
      return isKn ? "ಟೈಪ್ ಮಾಡುತ್ತಿದೆ..." : "Typing...";
    case "done":
      return isKn ? "ಸಿದ್ಧವಾಗಿದೆ ✓" : "Done ✓";
    case "error":
      return isKn ? "ದೋಷ" : "Error";
    case "idle":
    default:
      return isKn ? "ಮಾತಾಡಲು ಸಿದ್ಧ" : "Ready";
  }
}

export function applyKanglishPreview(text: string, enabled: boolean): string {
  if (!enabled || !text) return text;
  const map = new Map(KANGLISH_PREVIEW_MAP);
  return text
    .split("\n")
    .map((line) =>
      line
        .split(" ")
        .map((tok) => {
          const m = tok.match(/^([("'[]*)(.+?)([.,?!।)"'\]]*)$/);
          if (!m) return tok;
          const hit = map.get(m[2]);
          return hit ? `${m[1]}${hit}${m[3]}` : tok;
        })
        .join(" ")
    )
    .join("\n");
}
