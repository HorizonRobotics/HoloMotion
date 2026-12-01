use std::sync::Arc;

use hd_core::math::yaw_from_quat;

use crate::gait::{StandWalk, WalkState};

type Pose = [f64; 36];

pub(super) struct WalkingReference {
    gait: Arc<StandWalk>,
    order: Vec<usize>,
    default_q: Vec<f64>,
    height: f32,
    heading_offset: f64,
    state: WalkState,
    command: [f32; 3],
    previous: Pose,
    pub window: Option<[Pose; 22]>,
}

impl WalkingReference {
    pub fn new(gait: Arc<StandWalk>, order: &[usize], pose: Pose, heading_offset: f64) -> Self {
        let mut default_q = vec![0.; 29];
        for (model_index, robot_index) in order.iter().enumerate() {
            default_q[*robot_index] = pose[7 + model_index];
        }
        Self {
            gait,
            order: order.to_vec(),
            default_q,
            height: pose[2] as f32,
            heading_offset,
            state: WalkState {
                x: pose[0] as f32,
                y: pose[1] as f32,
                psi: yaw_from_quat(pose[3..7].try_into().unwrap()) as f32,
                ..Default::default()
            },
            command: [0.; 3],
            previous: pose,
            window: None,
        }
    }

    pub fn observe_velocity(&mut self, velocity: Option<[f64; 3]>) {
        self.command = self.gait.target(velocity.unwrap_or([0.; 3]));
    }

    pub fn velocity(&self) -> [f64; 3] {
        [
            self.state.vx as f64,
            self.state.vy as f64,
            self.state.wz as f64,
        ]
    }

    pub fn stopped(&self) -> bool {
        !self.state.stepping
            && self.velocity().iter().all(|value| value.abs() < 1e-4)
            && self.command.iter().all(|value| value.abs() < 1e-4)
    }

    fn pose(&self, state: &WalkState) -> Pose {
        let mut row = [0f32; 36];
        self.gait.row(state, &self.default_q, self.height, &mut row);
        let mut pose = row.map(f64::from);
        for (model_index, robot_index) in self.order.iter().enumerate() {
            pose[7 + model_index] = row[7 + robot_index] as f64;
        }
        pose
    }

    pub fn advance(&mut self, robot_yaw: f64) {
        let old_position = [self.state.x, self.state.y];
        StandWalk::recenter(&mut self.state);
        self.previous[0] += (self.state.x - old_position[0]) as f64;
        self.previous[1] += (self.state.y - old_position[1]) as f64;
        self.gait.advance(&mut self.state, self.command, 0.02);
        self.gait
            .leash(&mut self.state, (robot_yaw - self.heading_offset) as f32);
        let mut window = [[0.; 36]; 22];
        window[0] = self.previous;
        window[1] = self.pose(&self.state);
        let mut predicted = self.state;
        for pose in &mut window[2..] {
            self.gait.advance(&mut predicted, self.command, 0.02);
            *pose = self.pose(&predicted);
        }
        self.previous = window[1];
        self.window = Some(window);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gait::{GaitLibrary, WalkParams};
    use hd_core::{config::resolve_path, math::quat_from_yaw, RobotSpec};

    fn reference(order: &[usize], yaw: f64) -> WalkingReference {
        let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let library = GaitLibrary::load(
            &resolve_path("assets/gaits/holomotion_stand_walk.yaml"),
            &robot.joint_names,
        )
        .unwrap();
        let params = WalkParams::from_value(
            &serde_yaml::from_str(
                "{max_vx: 0.25, max_vy: 0.15, max_wz: 0.3, accel: 0.3, yaw_accel: 0.6}",
            )
            .unwrap(),
        )
        .unwrap();
        let mut pose = [0.; 36];
        pose[2] = 0.793;
        pose[3..7].copy_from_slice(&quat_from_yaw(yaw));
        for (model_index, robot_index) in order.iter().enumerate() {
            pose[7 + model_index] = robot.stand_q[*robot_index];
        }
        WalkingReference::new(Arc::new(StandWalk::new(library, params)), order, pose, -yaw)
    }

    #[test]
    fn velocity_is_bounded_and_missing_commands_stop() {
        let mut walk = reference(&(0..29).collect::<Vec<_>>(), 0.);
        walk.observe_velocity(Some([100., 0., 100.]));
        for _ in 0..100 {
            walk.advance(0.);
            assert!(walk.velocity()[0] <= 0.25001);
            assert!(walk.velocity()[2] <= 0.30001);
            assert!(walk.state.psi.abs() <= 0.50001);
            assert!(walk
                .window
                .as_ref()
                .unwrap()
                .iter()
                .flatten()
                .all(|value| value.is_finite()));
        }
        assert!(!walk.stopped());
        walk.observe_velocity(None);
        for _ in 0..100 {
            walk.advance(0.);
        }
        assert!(walk.stopped());
        assert!(walk
            .window
            .unwrap()
            .windows(2)
            .all(|rows| rows[0] == rows[1]));
    }

    #[test]
    fn turn_in_place_moves_the_legs_and_completes_the_last_step() {
        let mut walk = reference(&(0..29).collect::<Vec<_>>(), 0.);
        let stand = walk.previous;
        walk.observe_velocity(Some([0., 0., 0.3]));
        for _ in 0..75 {
            walk.advance(walk.state.psi as f64);
        }
        assert!(walk.state.stepping);
        assert!(!walk.stopped());
        assert!(walk.window.unwrap().iter().any(|pose| {
            pose[7..19]
                .iter()
                .zip(&stand[7..19])
                .any(|(q, q0)| (q - q0).abs() > 0.02)
        }));

        walk.observe_velocity(None);
        for _ in 0..25 {
            walk.advance(walk.state.psi as f64);
        }
        assert!(walk.velocity()[2].abs() < 1e-4);
        assert!(!walk.stopped());
        for _ in 0..100 {
            walk.advance(walk.state.psi as f64);
        }
        assert!(walk.stopped());
        assert!(walk.previous[7..]
            .iter()
            .zip(&stand[7..])
            .all(|(q, q0)| (q - q0).abs() < 1e-6));
    }

    #[test]
    fn gait_rows_respect_model_joint_order() {
        let order: Vec<_> = (0..29).collect();
        let reverse: Vec<_> = (0..29).rev().collect();
        let mut baseline = reference(&order, 0.);
        let mut reordered = reference(&reverse, 0.);
        for walk in [&mut baseline, &mut reordered] {
            walk.observe_velocity(Some([0.2, 0.1, 0.1]));
            for _ in 0..60 {
                walk.advance(0.);
            }
        }
        for (expected, actual) in baseline
            .window
            .unwrap()
            .iter()
            .zip(reordered.window.unwrap())
        {
            assert_eq!(expected[..7], actual[..7]);
            for (model_index, robot_index) in reverse.iter().enumerate() {
                assert_eq!(expected[7 + robot_index], actual[7 + model_index]);
            }
        }
    }
}
