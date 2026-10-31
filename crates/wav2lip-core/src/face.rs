use serde::{Deserialize, Serialize};

/// 96x96 Cropped Face Representation with lower-half masking
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceCropPatch {
    pub width: u32,
    pub height: u32,
    pub bbox: [u32; 4], // [ymin, xmin, ymax, xmax]
}

pub struct FaceMasker;

impl FaceMasker {
    /// Create the canonical Wav2Lip lower-half face mask (96x96)
    /// Upper half (rows 0..48) retains identity (alpha = 0.0, unmasked)
    /// Lower half (rows 48..96) is masked for speech generation (alpha = 1.0, masked)
    pub fn create_lower_half_mask(size: usize) -> Vec<f32> {
        let mut mask = vec![0.0f32; size * size];
        let mid = size / 2;
        let feather = 6.0f32;

        for y in 0..size {
            let alpha = if y < mid.saturating_sub(3) {
                0.0
            } else if y <= mid + 3 {
                (y as f32 - (mid as f32 - 3.0)) / feather
            } else {
                1.0
            };

            let row_start = y * size;
            mask[row_start..row_start + size].fill(alpha);
        }

        mask
    }

    /// Mask bottom half of 96x96 RGB image buffer (3 channels, 96*96*3) using contiguous slice fill
    pub fn apply_mask_to_rgb(rgb_data: &mut [u8], width: usize, height: usize) {
        let mid = height / 2;
        let start = mid * width * 3;
        if start < rgb_data.len() {
            rgb_data[start..].fill(0);
        }
    }

    /// Construct Wav2Lip 6-channel input tensor [6, size, size] normalized in [0.0, 1.0]
    /// Channels 0..3: lower-half masked target RGB; Channels 3..6: full reference identity RGB
    pub fn create_6ch_concat_tensor(
        masked_rgb: &[u8],
        ref_rgb: &[u8],
        size: usize,
    ) -> Vec<f32> {
        let plane = size * size;
        let mut out = vec![0.0f32; 6 * plane];
        if masked_rgb.len() < plane * 3 || ref_rgb.len() < plane * 3 {
            return out;
        }
        let inv = 1.0 / 255.0;
        for i in 0..plane {
            let base = i * 3;
            out[i] = masked_rgb[base] as f32 * inv;
            out[plane + i] = masked_rgb[base + 1] as f32 * inv;
            out[2 * plane + i] = masked_rgb[base + 2] as f32 * inv;
            out[3 * plane + i] = ref_rgb[base] as f32 * inv;
            out[4 * plane + i] = ref_rgb[base + 1] as f32 * inv;
            out[5 * plane + i] = ref_rgb[base + 2] as f32 * inv;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lower_half_mask() {
        let mask = FaceMasker::create_lower_half_mask(96);
        assert_eq!(mask.len(), 96 * 96);
        assert_eq!(mask[10 * 96 + 48], 0.0); // Top half unmasked
        assert_eq!(mask[80 * 96 + 48], 1.0); // Bottom half masked
    }
}
