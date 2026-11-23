#![allow(ambiguous_glob_reexports)]

pub mod config;
pub mod engine;
pub mod geometry;
pub mod image;
pub mod layout;
pub mod layout_text;
pub mod output;
#[cfg(feature = "pdf")]
pub mod pdf;
#[cfg(feature = "barcode")]
pub mod barcode1d;
#[cfg(feature = "barcode")]
pub mod qr;
pub mod recognition;
pub mod text;

#[cfg(feature = "barcode")]
pub use barcode1d::*;
pub use config::*;
pub use engine::*;
pub use geometry::*;
pub use image::*;
pub use layout::*;
pub use output::*;
#[cfg(feature = "barcode")]
pub use qr::*;
pub use recognition::*;
pub use text::*;

pub use crate::utils::{OcrError, Result};
