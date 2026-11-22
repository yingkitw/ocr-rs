//! Multi-component model archive (`OCRB`) — Tesseract `traineddata` parity.
//!
//! Tesseract ships language data as one `traineddata` file combining several
//! independently versioned components (unicharset, LSTM, DAWGs, …) behind a
//! TOC. This module defines our equivalent: a container bundling a CRNN model
//! (`OCR1` bytes), a dictionary word list, and future components in one
//! self-describing file. `--model` accepts both raw `OCR1` models and `OCRB`
//! bundles (dispatched on magic), so a per-language bundle replaces
//! `models/crnn-<lang>.bin` without any further code change.
//!
//! Layout (little-endian):
//! ```text
//! 0..4    magic b"OCRB"
//! 4..8    u32 version (1)
//! 8..12   u32 component_count N
//! 12..    N × 20-byte entry: kind u32 | offset u64 | length u64
//!         (offsets are absolute from byte 0)
//! ...     payloads
//! ```
//!
//! Duplicate kinds are preserved on round-trip; lookups return the first.
//! Unknown kinds are read as opaque bytes and written back verbatim, so
//! readers from newer writers never corrupt older data (and vice versa).

use crate::lang::Dictionary;
use crate::utils::{OcrError, Result};

/// Container magic (`OCRB` = OCR Bundle).
pub const MAGIC: &[u8; 4] = b"OCRB";
/// Container format version.
pub const VERSION: u32 = 1;

/// Component kind: a serialized CRNN model (`OCR1` bytes, see `model_format`).
pub const KIND_CRNN_MODEL: u32 = 1;
/// Component kind: dictionary word list (UTF-8, whitespace-separated words).
pub const KIND_DICTIONARY: u32 = 2;

/// One component: a kind tag and its payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveComponent {
    /// Component kind (`KIND_*`; unknown kinds pass through untouched).
    pub kind: u32,
    /// Payload bytes.
    pub data: Vec<u8>,
}

/// A parsed archive: the in-memory equivalent of a `traineddata` TOC.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Archive {
    components: Vec<ArchiveComponent>,
}

impl Archive {
    /// Parse an archive from bytes.
    pub fn read(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 12 {
            return Err(OcrError::Configuration("archive too small".into()));
        }
        if &bytes[0..4] != MAGIC {
            return Err(OcrError::Configuration("bad archive magic".into()));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(OcrError::Configuration(format!(
                "unsupported archive version {version}"
            )));
        }
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        const ENTRY: usize = 20; // kind u32 + offset u64 + length u64
        let table_end = 12usize + count * ENTRY;
        if table_end > bytes.len() {
            return Err(OcrError::Configuration(format!(
                "archive offset table ({count} entries) exceeds file size"
            )));
        }

        let mut components = Vec::with_capacity(count);
        for entry in 0..count {
            let base = 12 + entry * ENTRY;
            let kind = u32::from_le_bytes(bytes[base..base + 4].try_into().unwrap());
            let offset = u64::from_le_bytes(bytes[base + 4..base + 12].try_into().unwrap());
            let length = u64::from_le_bytes(bytes[base + 12..base + 20].try_into().unwrap());
            let start = offset as usize;
            let end = start
                .checked_add(length as usize)
                .ok_or_else(|| OcrError::Configuration("archive component overflows".into()))?;
            if end > bytes.len() {
                return Err(OcrError::Configuration(format!(
                    "archive component {entry} (kind {kind}) exceeds file size"
                )));
            }
            components.push(ArchiveComponent {
                kind,
                data: bytes[start..end].to_vec(),
            });
        }
        Ok(Self { components })
    }

    /// All components, in table order.
    pub fn components(&self) -> &[ArchiveComponent] {
        &self.components
    }

    /// Payload of the first component with this kind, if any.
    pub fn component(&self, kind: u32) -> Option<&[u8]> {
        self.components
            .iter()
            .find(|c| c.kind == kind)
            .map(|c| c.data.as_slice())
    }

    /// Bytes of the CRNN model component.
    pub fn crnn_model_bytes(&self) -> Option<&[u8]> {
        self.component(KIND_CRNN_MODEL)
    }

    /// Dictionary component decoded into a `Dictionary` (empty words on
    /// absent component — callers gate on `component(KIND_DICTIONARY)`).
    pub fn to_dictionary(&self) -> Dictionary {
        let mut dict = Dictionary::new();
        if let Some(bytes) = self.component(KIND_DICTIONARY)
            && let Ok(text) = String::from_utf8(bytes.to_vec())
        {
            dict.load_from_text(&text);
        }
        dict
    }}

/// Incremental archive writer.
#[derive(Debug, Default)]
pub struct ArchiveBuilder {
    components: Vec<ArchiveComponent>,
}

impl ArchiveBuilder {
    /// Start an empty archive.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a component (owned bytes; duplicate kinds allowed).
    pub fn add(mut self, kind: u32, data: Vec<u8>) -> Self {
        self.components.push(ArchiveComponent { kind, data });
        self
    }

    /// Serialize to bytes.
    pub fn build(self) -> Vec<u8> {
        const ENTRY: usize = 20; // kind u32 + offset u64 + length u64
        let count = self.components.len();
        let table_len = 12 + count * ENTRY;
        let mut buf = Vec::with_capacity(
            table_len + self.components.iter().map(|c| c.data.len()).sum::<usize>(),
        );
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&(count as u32).to_le_bytes());

        let mut offset = table_len as u64;
        for comp in &self.components {
            let len = comp.data.len() as u64;
            buf.extend_from_slice(&comp.kind.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            buf.extend_from_slice(&len.to_le_bytes());
            offset += len;
        }
        for comp in &self.components {
            buf.extend_from_slice(&comp.data);
        }
        buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_preserves_components() {
        let bytes = ArchiveBuilder::new()
            .add(KIND_CRNN_MODEL, vec![1, 2, 3])
            .add(KIND_DICTIONARY, b"the quick fox".to_vec())
            .build();

        let archive = Archive::read(&bytes).unwrap();
        assert_eq!(archive.component(KIND_CRNN_MODEL), Some(&[1, 2, 3][..]));
        assert_eq!(
            archive.component(KIND_DICTIONARY),
            Some(&b"the quick fox"[..])
        );
        assert_eq!(archive.components().len(), 2);
    }

    #[test]
    fn unknown_kinds_pass_through() {
        let bytes = ArchiveBuilder::new()
            .add(999, vec![7; 40])
            .add(KIND_CRNN_MODEL, b"OCR1payload".to_vec())
            .build();

        let archive = Archive::read(&bytes).unwrap();
        assert_eq!(archive.component(999), Some(&vec![7; 40][..]));
        assert_eq!(archive.component(KIND_CRNN_MODEL), Some(&b"OCR1payload"[..]));
        // Re-writing unknown data must be byte-stable.
        let rebuilt = archive
            .components()
            .iter()
            .fold(ArchiveBuilder::new(), |b, c| b.add(c.kind, c.data.clone()))
            .build();
        assert_eq!(Archive::read(&rebuilt).unwrap(), archive);
    }

    #[test]
    fn duplicate_kind_lookup_returns_first() {
        let bytes = ArchiveBuilder::new()
            .add(KIND_DICTIONARY, b"first".to_vec())
            .add(KIND_DICTIONARY, b"second".to_vec())
            .build();

        let archive = Archive::read(&bytes).unwrap();
        assert_eq!(archive.component(KIND_DICTIONARY), Some(&b"first"[..]));
        assert_eq!(archive.components().len(), 2);
    }

    #[test]
    fn empty_archive_round_trips() {
        let bytes = ArchiveBuilder::new().build();
        let archive = Archive::read(&bytes).unwrap();
        assert!(archive.components().is_empty());
        assert_eq!(archive.crnn_model_bytes(), None);
    }

    #[test]
    fn bad_magic_rejected() {
        let mut bytes = ArchiveBuilder::new().add(KIND_CRNN_MODEL, vec![1]).build();
        bytes[0] = b'X';
        assert!(Archive::read(&bytes).is_err());
    }

    #[test]
    fn unsupported_version_rejected() {
        let mut bytes = ArchiveBuilder::new().build();
        bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(Archive::read(&bytes).is_err());
    }

    #[test]
    fn truncated_table_rejected() {
        let bytes = ArchiveBuilder::new().add(KIND_CRNN_MODEL, vec![1]).build();
        assert!(Archive::read(&bytes[..10]).is_err());
        // A count of 3 with no table present is rejected, not misread.
        let mut bytes = ArchiveBuilder::new().build();
        bytes[8..12].copy_from_slice(&3u32.to_le_bytes());
        assert!(Archive::read(&bytes).is_err());
    }

    #[test]
    fn out_of_bounds_component_rejected() {
        let mut bytes = ArchiveBuilder::new().add(KIND_CRNN_MODEL, vec![1]).build();
        // Point the entry at data past the end of the file.
        let offset_field = 12 + 4;
        let payload = (bytes.len() + 1) as u64;
        bytes[offset_field..offset_field + 8].copy_from_slice(&payload.to_le_bytes());
        assert!(Archive::read(&bytes).is_err());
    }

    #[test]
    fn dictionary_component_decodes() {
        let bytes = ArchiveBuilder::new()
            .add(KIND_DICTIONARY, "The QUICK fox2".as_bytes().to_vec())
            .build();
        let dict = Archive::read(&bytes).unwrap().to_dictionary();
        assert!(dict.contains("quick"));
        assert!(dict.contains("fox2"));
        assert!(!dict.contains("zebra"));
    }
}
