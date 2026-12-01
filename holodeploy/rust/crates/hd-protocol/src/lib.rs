//! Shared wire formats, arrays, and state readers for deployment services.
//! This crate has no XR SDK, model inference, runtime, or transport dependency.

pub mod codec;
pub mod holomotion_ref;
pub mod ndarray;
pub mod npz;
pub mod operator_xr;
pub mod robot_stream;
pub mod teleop;
pub mod util;
