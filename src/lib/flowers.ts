import type { FlowerPalette } from "../types/app";

export function getSeasonalFlower(date = new Date()): { flower: FlowerPalette; en: string; kn: string } {
  const m = date.getMonth();
  if (m === 11) return { flower: "sevantige", en: "Sevantige (Winter)", kn: "ಸೇವಂತಿಗೆ (ಚಳಿಗಾಲ)" };
  if (m === 0 || m === 1) return { flower: "mallige", en: "Mallige (Winter)", kn: "ಮಲ್ಲಿಗೆ (ಶಿಶಿರ)" };
  if (m >= 2 && m <= 4) return { flower: "mallige", en: "Mallige (Summer)", kn: "ಮಲ್ಲಿಗೆ (ಬೇಸಿಗೆ)" };
  if (m >= 5 && m <= 6) return { flower: "sampige", en: "Sampige (Monsoon)", kn: "ಸಂಪಿಗೆ (ಮಳೆಗಾಲ)" };
  if (m >= 7 && m <= 8) return { flower: "neelambari", en: "Neelambari (Monsoon)", kn: "ನೀಲಾಂಬರಿ (ಮಳೆಗಾಲ)" };
  if (m === 9) return { flower: "kanakaambara", en: "Kanakaambara (Festive)", kn: "ಕನಕಾಂಬರ (ಶರತ್)" };
  return { flower: "sevantige", en: "Sevantige (Festive)", kn: "ಸೇವಂತಿಗೆ (ಶರತ್)" };
}
