//! Hex-inspired deterministic state machine for global dictation hotkeys
//! (Hold-to-Talk vs Tap-to-Toggle) and one-key Undo (Issue #3).

use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Hold,
    Toggle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum State {
    Idle,
    Listening { mode: Mode },
    Transcribing,
    Pasting,
    Error(String),
}

#[derive(Debug)]
pub struct DictationFsm {
    pub state: State,
    pub last_pasted_chars: usize,
    pub last_paste_time: Option<Instant>,
    pub hotkey_pressed_at: Option<Instant>,
}

impl Default for DictationFsm {
    fn default() -> Self {
        Self::new()
    }
}

impl DictationFsm {
    pub const HOLD_THRESHOLD: Duration = Duration::from_millis(350);
    pub const UNDO_WINDOW: Duration = Duration::from_secs(15);

    pub fn new() -> Self {
        Self {
            state: State::Idle,
            last_pasted_chars: 0,
            last_paste_time: None,
            hotkey_pressed_at: None,
        }
    }

    pub fn on_hotkey_press(&mut self, now: Instant) {
        match &self.state {
            State::Idle | State::Error(_) => {
                self.hotkey_pressed_at = Some(now);
                self.state = State::Listening { mode: Mode::Hold };
            }
            State::Listening { mode: Mode::Toggle } => {
                self.state = State::Transcribing;
            }
            State::Listening { mode: Mode::Hold } | State::Transcribing | State::Pasting => {}
        }
    }

    pub fn on_hotkey_release(&mut self, now: Instant) {
        if let State::Listening { mode: Mode::Hold } = &self.state {
            if let Some(pressed_at) = self.hotkey_pressed_at {
                if now.saturating_duration_since(pressed_at) >= Self::HOLD_THRESHOLD {
                    self.state = State::Transcribing;
                } else {
                    self.state = State::Listening { mode: Mode::Toggle };
                }
            } else {
                // Recover from missing timestamp so Hold mode can never get stuck.
                self.state = State::Listening { mode: Mode::Toggle };
            }
        }
        self.hotkey_pressed_at = None;
    }

    pub fn on_transcription_complete(&mut self, text: &str, now: Instant) {
        if matches!(self.state, State::Transcribing) {
            self.state = State::Pasting;
            self.last_pasted_chars = text.chars().count();
            self.last_paste_time = Some(now);
        }
    }

    pub fn on_paste_complete(&mut self) {
        if matches!(self.state, State::Pasting) {
            self.state = State::Idle;
        }
    }

    /// Consume the one-key undo token if still inside the 15-second window.
    pub fn take_undo(&mut self, now: Instant) -> Option<usize> {
        let t = self.last_paste_time?;
        let chars = self.last_pasted_chars;
        self.last_pasted_chars = 0;
        self.last_paste_time = None;
        if chars > 0 && now.saturating_duration_since(t) <= Self::UNDO_WINDOW {
            Some(chars)
        } else {
            None
        }
    }

    pub fn on_error(&mut self, message: impl Into<String>) {
        self.hotkey_pressed_at = None;
        self.state = State::Error(message.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_mode_stops_on_release() {
        let mut fsm = DictationFsm::new();
        let t0 = Instant::now();
        fsm.on_hotkey_press(t0);
        assert_eq!(fsm.state, State::Listening { mode: Mode::Hold });
        fsm.on_hotkey_release(t0 + Duration::from_millis(500));
        assert_eq!(fsm.state, State::Transcribing);
    }

    #[test]
    fn tap_mode_locks_until_second_press() {
        let mut fsm = DictationFsm::new();
        let t0 = Instant::now();
        fsm.on_hotkey_press(t0);
        fsm.on_hotkey_release(t0 + Duration::from_millis(120));
        assert_eq!(fsm.state, State::Listening { mode: Mode::Toggle });
        fsm.on_hotkey_press(t0 + Duration::from_secs(3));
        assert_eq!(fsm.state, State::Transcribing);
    }

    #[test]
    fn undo_only_fires_once_within_window() {
        let mut fsm = DictationFsm::new();
        let t0 = Instant::now();
        fsm.on_hotkey_press(t0);
        fsm.on_hotkey_release(t0 + Duration::from_millis(450));
        fsm.on_transcription_complete("ನಮಸ್ಕಾರ", t0 + Duration::from_secs(1));
        fsm.on_paste_complete();
        assert_eq!(fsm.state, State::Idle);
        assert_eq!(fsm.take_undo(t0 + Duration::from_secs(5)), Some(7));
        assert_eq!(fsm.take_undo(t0 + Duration::from_secs(6)), None);
    }

    #[test]
    fn undo_expires_after_window() {
        let mut fsm = DictationFsm::new();
        let t0 = Instant::now();
        fsm.on_hotkey_press(t0);
        fsm.on_hotkey_release(t0 + Duration::from_millis(450));
        fsm.on_transcription_complete("ಹಲೋ", t0 + Duration::from_secs(1));
        fsm.on_paste_complete();
        assert_eq!(fsm.take_undo(t0 + Duration::from_secs(20)), None);
    }
}
