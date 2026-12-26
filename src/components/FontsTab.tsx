import type React from "react";
import type {
  DownloadFontCandidate,
  FontDetectionReport,
  FontFamilyStatus,
} from "../types/app";

export interface FontsTabProps {
  fontBusy: boolean;
  fontNotice: string | null;
  downloadCandidates: DownloadFontCandidate[];
  fontReport: FontDetectionReport | null;
  showMissingFonts: boolean;
  labels: {
    importFontBtn: string;
    scanDownloads: string;
    installNotoBtn: string;
    installBtn: string;
    filesDetectedLabel: string;
    installedBadge: string;
    notFoundBadge: string;
    oneClickInstall: string;
    downloadBtn: string;
    hideOtherFonts: string;
    showOtherFonts: string;
  };
  onFontUpload: (e: React.ChangeEvent<HTMLInputElement>) => void;
  onScanDownloads: () => void;
  onInstallNotoDirect: () => void;
  onInstallFromDownloads: (cand: DownloadFontCandidate) => void;
  onOpenOfficialFontPage: (fam: FontFamilyStatus) => void;
  onToggleShowMissing: () => void;
}

export function FontsTab({
  fontBusy,
  fontNotice,
  downloadCandidates,
  fontReport,
  showMissingFonts,
  labels,
  onFontUpload,
  onScanDownloads,
  onInstallNotoDirect,
  onInstallFromDownloads,
  onOpenOfficialFontPage,
  onToggleShowMissing,
}: FontsTabProps) {
  return (
    <div className="fonts-body">
      <div className="fonts-toolbar">
        <label className="quiet-action font-upload-btn">
          {labels.importFontBtn}
          <input
            type="file"
            accept=".ttf,.otf,.zip"
            onChange={onFontUpload}
            hidden
          />
        </label>
        <button
          type="button"
          className="quiet-action"
          disabled={fontBusy}
          onClick={onScanDownloads}
        >
          {labels.scanDownloads}
        </button>
        <button
          type="button"
          className="quiet-action"
          disabled={fontBusy}
          onClick={onInstallNotoDirect}
        >
          {labels.installNotoBtn}
        </button>
      </div>
      {fontNotice && <p className="font-notice">{fontNotice}</p>}
      {downloadCandidates.length > 0 && (
        <ul className="font-list">
          {downloadCandidates.map((cand) => (
            <li key={cand.path} className="font-item">
              <div>
                <strong>{cand.filename}</strong>
                <small>{cand.sizeKb} KB</small>
              </div>
              <button
                type="button"
                className="quiet-action"
                disabled={fontBusy}
                onClick={() => onInstallFromDownloads(cand)}
              >
                {labels.installBtn}
              </button>
            </li>
          ))}
        </ul>
      )}
      {fontReport && (
        <>
          <ul className="font-list">
            {fontReport.families
              .filter((fam) => fam.installed || showMissingFonts)
              .map((fam) => (
                <li key={fam.id} className="font-item">
                  <div>
                    <strong>{fam.label}</strong>
                    <small>
                      {fam.installed
                        ? `${fam.matchedFiles.length} ${labels.filesDetectedLabel}`
                        : fam.licenseNote}
                    </small>
                  </div>
                  <div className="font-actions">
                    <span className={`font-badge ${fam.installed ? "is-ok" : ""}`}>
                      {fam.installed ? labels.installedBadge : labels.notFoundBadge}
                    </span>
                    {fam.id === "noto" && !fam.installed && (
                      <button
                        type="button"
                        className="quiet-action"
                        disabled={fontBusy}
                        onClick={onInstallNotoDirect}
                      >
                        {labels.oneClickInstall}
                      </button>
                    )}
                    {!fam.installed && fam.officialUrl && (
                      <button
                        type="button"
                        className="quiet-action"
                        onClick={() => onOpenOfficialFontPage(fam)}
                      >
                        {labels.downloadBtn}
                      </button>
                    )}
                  </div>
                </li>
              ))}
          </ul>
          {fontReport.families.some((fam) => !fam.installed) && (
            <button
              type="button"
              className="quiet-link"
              onClick={onToggleShowMissing}
            >
              {showMissingFonts
                ? labels.hideOtherFonts
                : `${labels.showOtherFonts} (${fontReport.families.filter((f) => !f.installed).length})`}
            </button>
          )}
        </>
      )}
    </div>
  );
}
