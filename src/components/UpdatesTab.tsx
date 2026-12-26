import { invoke } from "@tauri-apps/api/core";

export interface UpdatesTabProps {
  autoAirUpdate: boolean;
  updateStatus: string;
  labels: {
    airUpdateTitle: string;
    airUpdateSub: string;
    autoUpdateOn: string;
    autoUpdateOff: string;
    checkingUpdates: string;
    checkNow: string;
    aboutVersionTitle: string;
    aboutVersionSub: string;
    githubBtn: string;
    helpIssuesBtn: string;
    sanchayaTitle: string;
    sanchayaSub: string;
    upstreamRepoBtn: string;
    tipsTitle: string;
    tipsSub: string;
  };
  onToggleAutoAirUpdate: (next: boolean) => void;
  onSetUpdateStatus: (status: string) => void;
  onOpenExternalLink: (url: string) => void;
}

export function UpdatesTab({
  autoAirUpdate,
  updateStatus,
  labels,
  onToggleAutoAirUpdate,
  onSetUpdateStatus,
  onOpenExternalLink,
}: UpdatesTabProps) {
  return (
    <div className="fonts-body">
      <div className="font-item">
        <div>
          <strong>{labels.airUpdateTitle}</strong>
          <small>{labels.airUpdateSub}</small>
        </div>
        <div className="font-actions">
          <button
            type="button"
            className="quiet-action"
            aria-pressed={autoAirUpdate}
            onClick={() => onToggleAutoAirUpdate(!autoAirUpdate)}
          >
            {autoAirUpdate ? labels.autoUpdateOn : labels.autoUpdateOff}
          </button>
          <button
            type="button"
            className="quiet-action"
            onClick={() => {
              onSetUpdateStatus(labels.checkingUpdates);
              void invoke<string>("check_for_app_update")
                .then((msg) => onSetUpdateStatus(msg))
                .catch((err) => onSetUpdateStatus(String(err)));
            }}
          >
            {labels.checkNow}
          </button>
        </div>
      </div>
      {updateStatus && <p className="font-notice">{updateStatus}</p>}
      <div className="font-item">
        <div>
          <strong>{labels.aboutVersionTitle}</strong>
          <small>{labels.aboutVersionSub}</small>
        </div>
        <div className="font-actions">
          <button
            type="button"
            className="quiet-action"
            onClick={() => onOpenExternalLink("https://github.com/Gowda1007/mallige")}
          >
            {labels.githubBtn}
          </button>
          <button
            type="button"
            className="quiet-action"
            onClick={() => onOpenExternalLink("https://github.com/Gowda1007/mallige/issues")}
          >
            {labels.helpIssuesBtn}
          </button>
        </div>
      </div>
      <div className="font-item">
        <div>
          <strong>{labels.sanchayaTitle}</strong>
          <small>{labels.sanchayaSub}</small>
        </div>
        <button
          type="button"
          className="quiet-action"
          onClick={() => onOpenExternalLink("https://github.com/sanchaya/kannada-font-converter")}
        >
          {labels.upstreamRepoBtn}
        </button>
      </div>
      <div className="font-item">
        <div>
          <strong>{labels.tipsTitle}</strong>
          <small>{labels.tipsSub}</small>
        </div>
      </div>
    </div>
  );
}
