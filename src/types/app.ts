export type InputMode = "unicode" | "nudi";
export type MicSource = "phone" | "pc";
export type AsrMode = "formal" | "casual" | "kanglish" | "unprompted";

export type AsrStatus = {
  asrReady: boolean;
  modelReady: boolean;
  modelDir: string;
  lexiconReady: boolean;
  suiteReady: boolean;
  maxClipSeconds: number;
  modes: string[];
};

export type AppView = "main" | "settings";
export type SettingsTab = "general" | "typing" | "fonts" | "updates";
export type PillAnim = "flower" | "waves" | "halo";
export type PillIntensity = "gentle" | "balanced" | "vivid";
export type FlowerPalette = "mallige" | "sampige" | "sevantige" | "kanakaambara" | "neelambari";
export type FlowerChoice = "seasonal" | FlowerPalette;
export type ThemeMode = "system" | "dark" | "light";
export type TypingLayout = "off" | "phonetic" | "kagapa" | "inscript";
export type DictationPhase = "idle" | "listening" | "transcribing" | "pasting" | "done" | "error";

export interface ActiveAppContext {
  processName: string;
  keyboardLayoutId: string;
  keyboardLayoutLabel: string;
  isWordOrDtp: boolean;
  isLegacyDtp?: boolean;
  recommendedMode?: string;
  recommendedFontId?: string;
}

export interface LanInterface {
  name: string;
  ip: string;
  isVpn: boolean;
}

export interface LegacyFontInfo {
  id: string;
  label: string;
}

export interface FontFamilyStatus {
  id: string;
  label: string;
  installed: boolean;
  matchedFiles: string[];
  officialUrl: string | null;
  licenseNote: string;
  guide: string;
}

export interface FontDetectionReport {
  os: string;
  fontInstallDir: string;
  installedCount: number;
  families: FontFamilyStatus[];
}

export interface DownloadFontCandidate {
  filename: string;
  path: string;
  sizeKb: number;
}
