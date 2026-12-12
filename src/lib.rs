#![allow(ambiguous_glob_reexports)]

pub mod api;
pub mod compute;
pub mod core;
pub mod image;
pub mod lang;
pub mod layout;
#[cfg(feature = "onnx")]
pub mod onnx;
pub mod recognition;
#[cfg(feature = "web-api")]
pub mod server;
pub mod synthetic;
pub mod training;
pub mod utils;
pub mod webocr;

/// Kani model-checking proof harnesses (`cargo kani`); compiled only under `cfg(kani)`.
#[cfg(kani)]
mod kani_proofs;


pub use api::*;
pub use utils::{OcrError, Result};
