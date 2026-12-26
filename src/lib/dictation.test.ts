import { describe, expect, it } from "vitest";
import { applyKanglishPreview, formatPillStatusLabel } from "./dictation";

describe("dictation helpers", () => {
  it("formats bilingual pill labels", () => {
    expect(formatPillStatusLabel("listening", false)).toBe("Listening...");
    expect(formatPillStatusLabel("listening", true)).toBe("ಕೇಳುತ್ತಿದೆ...");
    expect(formatPillStatusLabel("done", false)).toBe("Done ✓");
  });

  it("toggles runtime kanglish formatting cleanly", () => {
    const sample = "ಫ್ಲಿಪ್ಕಾರ್ಟ್ ಮೀಟಿಂಗ್ ಮೆಸೇಜ್, ಕಾರ್ಯಕ್ರಮ";
    expect(applyKanglishPreview(sample, false)).toBe(sample);
    expect(applyKanglishPreview(sample, true)).toBe("Flipkart meeting message, ಕಾರ್ಯಕ್ರಮ");
  });
});
