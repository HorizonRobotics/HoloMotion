//! Policy-independent Operator headset gestures, driven by validated SDK input groups and a host clock.
//! Left-click actions happen on release so a dual-stick stop can cancel them.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Buttons {
    pub left: bool,
    pub right: bool,
    pub a: bool,
    pub b: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Gesture {
    CycleMode,
    Record,
    Failure,
    Estop,
    /// A / B pressed inside the one-second collection debounce: no event, but reported.
    Debounced,
}

const ESTOP_HOLD_S: f64 = 0.3;

#[derive(Default)]
pub(super) struct OperatorControls {
    buttons: Buttons,
    left_pending: bool,
    left_cancelled: bool,
    both_since: Option<f64>,
    stopped: bool,
    last_record_at: Option<f64>,
}

impl OperatorControls {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// A complete, validated SDK input context. at is its trusted receipt time.
    pub fn observe(&mut self, buttons: Buttons, at: f64) -> Vec<Gesture> {
        let previous = self.buttons;
        self.buttons = buttons;
        if buttons.left && buttons.right {
            self.left_pending = false;
            self.left_cancelled = true;
            self.both_since.get_or_insert(at);
            return self.check_stop(at).into_iter().collect();
        }
        self.both_since = None;
        let mut out = Vec::new();
        if !buttons.left && !buttons.right {
            self.stopped = false;
        }
        if !previous.left && buttons.left && !buttons.right {
            self.left_pending = !self.left_cancelled && !self.stopped;
        }
        if previous.left && !buttons.left {
            if self.left_pending && !self.left_cancelled && !buttons.right && !self.stopped {
                out.push(Gesture::CycleMode);
            }
            self.left_pending = false;
            self.left_cancelled = false;
        }
        if !self.stopped && !(buttons.a && buttons.b) {
            let gesture = if buttons.a && !previous.a {
                Some(Gesture::Record)
            } else if buttons.b && !previous.b {
                Some(Gesture::Failure)
            } else {
                None
            };
            // Same one-second debounce as the existing HoloMotion collection UI.
            if let Some(gesture) = gesture {
                if self.last_record_at.is_none_or(|last| at - last >= 1.0) {
                    self.last_record_at = Some(at);
                    out.push(gesture);
                } else {
                    out.push(Gesture::Debounced);
                }
            }
        }
        out
    }

    /// Holding needs fresh snapshots matching the last complete event context.
    /// A newer, unassembled context cannot manufacture an edge or carry a timer.
    pub fn advance(&mut self, buttons: Buttons, now: f64) -> Option<Gesture> {
        if buttons.left != self.buttons.left || buttons.right != self.buttons.right {
            self.both_since = None;
            return None;
        }
        if buttons.left && buttons.right {
            self.check_stop(now)
        } else {
            self.both_since = None;
            None
        }
    }

    pub fn cancel_mode(&mut self) {
        self.left_pending = false;
        self.left_cancelled |= self.buttons.left;
    }

    /// An incomplete SDK input group is pending: no gesture can fire from it, but a dual-stick
    /// hold that started in a complete, validated context keeps its start time. The ESTOP still
    /// needs the next complete context with both sticks held (`observe` resets on release).
    pub fn pause(&mut self) {}

    fn check_stop(&mut self, now: f64) -> Option<Gesture> {
        if !self.stopped && self.both_since.is_some_and(|at| now - at > ESTOP_HOLD_S) {
            self.stopped = true;
            self.left_pending = false;
            self.left_cancelled = true;
            Some(Gesture::Estop)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_left_click_switches_on_release_only() {
        let mut g = OperatorControls::default();
        assert!(g
            .observe(
                Buttons {
                    left: true,
                    ..Default::default()
                },
                1.0
            )
            .is_empty());
        assert_eq!(g.observe(Buttons::default(), 1.1), [Gesture::CycleMode]);
        assert!(g.observe(Buttons::default(), 1.2).is_empty());
    }

    #[test]
    fn both_sticks_require_more_than_point_three_seconds_and_fire_once() {
        let mut g = OperatorControls::default();
        let both = Buttons {
            left: true,
            right: true,
            ..Default::default()
        };
        assert!(g.observe(both, 0.0).is_empty());
        assert_eq!(g.advance(both, 0.299), None);
        assert_eq!(g.advance(both, 0.3), None);
        assert_eq!(g.advance(both, 0.301), Some(Gesture::Estop));
        assert_eq!(g.advance(both, 1.0), None);
        assert!(g.observe(Buttons::default(), 1.1).is_empty());
        assert!(g.observe(both, 2.0).is_empty());
        assert_eq!(g.advance(both, 2.301), Some(Gesture::Estop));
    }

    #[test]
    fn right_click_cancels_a_pending_mode_even_if_the_chord_is_short() {
        let mut g = OperatorControls::default();
        let left = Buttons {
            left: true,
            ..Default::default()
        };
        let both = Buttons {
            right: true,
            ..left
        };
        assert!(g.observe(left, 0.0).is_empty());
        assert!(g.observe(both, 0.1).is_empty());
        assert!(g.observe(left, 0.2).is_empty());
        assert!(g.observe(Buttons::default(), 0.25).is_empty());
        assert!(g.observe(left, 0.4).is_empty());
        assert_eq!(g.observe(Buttons::default(), 0.5), [Gesture::CycleMode]);
    }

    #[test]
    fn right_first_chord_also_cancels_mode_and_recording() {
        let mut g = OperatorControls::default();
        assert!(g
            .observe(
                Buttons {
                    right: true,
                    ..Default::default()
                },
                0.0
            )
            .is_empty());
        let both = Buttons {
            left: true,
            right: true,
            a: true,
            ..Default::default()
        };
        assert!(g.observe(both, 0.1).is_empty());
        assert_eq!(g.advance(both, 0.401), Some(Gesture::Estop));
        assert!(g.observe(Buttons::default(), 0.5).is_empty());
    }

    #[test]
    fn incomplete_input_groups_keep_the_estop_hold_timer() {
        let both = Buttons { left: true, right: true, ..Default::default() };
        let mut g = OperatorControls::default();
        assert!(g.observe(both, 0.0).is_empty());
        g.pause(); // SDK group still incomplete at 0.2 s: no gesture, timer kept
        assert_eq!(g.observe(both, 0.35), [Gesture::Estop], "0.35 s since the validated press");
        // a release seen in a complete context still cancels the hold
        let mut g = OperatorControls::default();
        g.observe(both, 0.0);
        g.pause();
        assert!(g.observe(Buttons::default(), 0.2).is_empty());
        assert!(g.observe(both, 0.35).is_empty(), "new hold starts at 0.35 s");
        assert_eq!(g.advance(both, 0.66), Some(Gesture::Estop));
    }

    #[test]
    fn recording_is_a_single_rising_edge_and_does_not_need_a_grip() {
        let mut g = OperatorControls::default();
        let a = Buttons {
            a: true,
            ..Default::default()
        };
        assert_eq!(g.observe(a, 0.0), [Gesture::Record]);
        assert!(g.observe(a, 0.1).is_empty());
        assert!(g.observe(Buttons::default(), 0.2).is_empty());
        assert_eq!(g.observe(a, 0.3), [Gesture::Debounced], "debounce a second click, reported");
        assert!(g.observe(Buttons::default(), 1.0).is_empty());
        assert_eq!(g.observe(a, 1.1), [Gesture::Record]);
        assert_eq!(
            g.observe(
                Buttons {
                    b: true,
                    ..Default::default()
                },
                2.2
            ),
            [Gesture::Failure]
        );
    }

    #[test]
    fn gaps_reset_chord_continuity_and_cancel_mode_release() {
        let mut g = OperatorControls::default();
        let both = Buttons {
            left: true,
            right: true,
            ..Default::default()
        };
        g.observe(both, 0.0);
        g.reset();
        assert_eq!(g.advance(both, 1.0), None);
        assert!(g.observe(Buttons::default(), 1.1).is_empty());
        let left = Buttons {
            left: true,
            ..Default::default()
        };
        g.observe(left, 2.0);
        g.reset();
        assert!(g.observe(Buttons::default(), 2.1).is_empty());
    }

    #[test]
    fn a_snapshot_without_assembled_edges_cannot_start_a_timer_or_switch_modes() {
        let mut g = OperatorControls::default();
        let both = Buttons {
            left: true,
            right: true,
            ..Default::default()
        };
        assert_eq!(g.advance(both, 0.0), None);
        assert_eq!(g.advance(both, 0.5), None);
        assert!(g.observe(Buttons::default(), 0.6).is_empty());
    }
}
