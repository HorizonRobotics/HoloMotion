//! Model-specific reference construction, kept outside the generic control contract.
//! `sonic_vr` provides the G1 forward kinematics / VR body-target mapping shared by
//! the HoloMotion Operator XR path (`hd_io::operator`), despite its legacy name.
pub mod holomotion;
pub mod link_fk;
pub mod sonic_vr;
