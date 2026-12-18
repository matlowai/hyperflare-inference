/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Temporal RGB patch packing with configurable image envelope tokens.

use super::*;

/// Token IDs resolved once from the loaded tokenizer for a bracketed image envelope.
#[derive(Clone, Copy)]
pub(crate) struct ResolvedEnvelope {
    pub(crate) image_id: u32,
    pub(crate) start_id: u32,
    pub(crate) end_id: u32,
}

/// Start/feature/end token envelope (`image_token`, `start_token`, `end_token`)
/// used by string-configured envelope profiles such as `PatchMerge`.
#[derive(Clone)]
pub(crate) struct Envelope {
    image_token: String,
    start_token: String,
    end_token: String,
    resolved: Option<ResolvedEnvelope>,
}

impl Envelope {
    pub(super) fn load(image_token: String, start_token: String, end_token: String) -> Result<Self> {
        if [&image_token, &start_token, &end_token]
            .iter()
            .any(|s| s.is_empty())
            || image_token == start_token
            || image_token == end_token
            || start_token == end_token
        {
            return Err("invalid image envelope tokens".into());
        }
        Ok(Self {
            image_token,
            start_token,
            end_token,
            resolved: None,
        })
    }

    pub(super) fn resolve(&self, frontend: &Frontend) -> Result<ResolvedEnvelope> {
        if let Some(resolved) = self.resolved {
            return Ok(resolved);
        }
        let image_ids = frontend.encode(&self.image_token, false)?;
        let [image_id] = image_ids.as_slice() else {
            return Err("image placeholder must encode one token".into());
        };
        let envelope_id = |marker: &str| -> Result<u32> {
            let ids = frontend.encode(marker, false)?;
            match ids.as_slice() {
                [id] => Ok(*id),
                _ => Err("image envelope marker must encode one token".into()),
            }
        };
        let start_id = envelope_id(&self.start_token)?;
        let end_id = envelope_id(&self.end_token)?;
        if *image_id == start_id || *image_id == end_id || start_id == end_id {
            return Err("image envelope tokens must encode distinct token IDs".into());
        }
        Ok(ResolvedEnvelope {
            image_id: *image_id,
            start_id,
            end_id,
        })
    }

    pub(super) fn bind_frontend(&mut self, frontend: &Frontend) -> Result<ResolvedEnvelope> {
        self.resolved = None;
        let resolved = self.resolve(frontend)?;
        self.resolved = Some(resolved);
        Ok(resolved)
    }

    pub(super) fn expand(
        &self,
        frontend: &Frontend,
        prompt_token_ids: &[u32],
        images: &ProcessedImages,
    ) -> Result<ImagePrompt> {
        let resolved = self.resolve(frontend)?;
        let placeholder_count = prompt_token_ids
            .iter()
            .filter(|id| **id == resolved.image_id)
            .count();
        if placeholder_count != images.geometry.len() {
            return Err("image placeholder count does not match input images".into());
        }
        let extra_tokens: usize = images.geometry.iter().map(|g| g.tokens + 1).sum();
        let total = prompt_token_ids.len() + extra_tokens;
        let mut token_ids = Vec::with_capacity(total);
        let mut mm_token_type_ids = Vec::with_capacity(total);
        let mut geometry = images.geometry.iter();
        for &id in prompt_token_ids {
            if id == resolved.image_id {
                let tokens = geometry.next().expect("placeholder count was checked").tokens;
                token_ids.push(resolved.start_id);
                mm_token_type_ids.push(0);
                token_ids.extend(std::iter::repeat_n(resolved.image_id, tokens));
                mm_token_type_ids.extend(std::iter::repeat_n(1, tokens));
                token_ids.push(resolved.end_id);
                mm_token_type_ids.push(0);
            } else {
                token_ids.push(id);
                mm_token_type_ids.push(0);
            }
        }
        Ok(ImagePrompt {
            position_ids: std::array::from_fn(|_| (0..token_ids.len() as i64).collect()),
            token_ids,
            mm_token_type_ids,
            rope_delta: 0,
        })
    }
}

#[derive(Clone)]
pub(super) struct Processor {
    pub(super) patches: patches::PatchProcessor,
    pub(super) envelope: Envelope,
}

impl Processor {
    pub(super) fn load(settings: PatchMergeImageSettings, limits: ImageLimits) -> Result<Self> {
        if settings.patch_size != 14
            || settings.min_pixels == 0
            || settings.max_pixels < settings.min_pixels
            || settings.image_mean.iter().any(|x| !x.is_finite())
            || settings
                .image_std
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err("invalid temporal patch-merge image settings".into());
        }
        let envelope = Envelope::load(
            settings.image_token,
            settings.start_token,
            settings.end_token,
        )?;
        Ok(Self {
            patches: patches::PatchProcessor {
                limits,
                patch_size: settings.patch_size,
                min_pixels: settings.min_pixels,
                max_pixels: settings.max_pixels,
                normalization: patches::Normalization::ScaledChannel {
                    mean: settings.image_mean,
                    std: settings.image_std,
                },
                resize: resize::resize,
            },
            envelope,
        })
    }

    pub(super) fn max_feature_tokens(&self) -> usize {
        // Bound every geometry() branch across aspect ratios up to 200: nominal max_pixels
        // (with a 1-token floor), downscale short-side clamp, and ceil-rounded upscale
        // (only reachable when min_pixels exceeds one factor*factor patch group).
        let factor = self.patches.patch_size * MERGE;
        let min_area = factor * factor;
        let factor_f = factor as f64;
        let nominal = (self.patches.max_pixels / min_area).max(1);
        let downscale_clamped =
            ((200.0 * self.patches.max_pixels as f64).sqrt() / factor_f).floor() as usize;
        let upscale_ceiled = if self.patches.min_pixels > min_area {
            let min_f = self.patches.min_pixels as f64;
            (((min_f / 200.0).sqrt() / factor_f + 1.0)
                * ((200.0 * min_f).sqrt() / factor_f + 1.0))
                .floor() as usize
        } else {
            0
        };
        nominal
            .max(downscale_clamped)
            .max(upscale_ceiled)
            .min(self.patches.limits.max_patches_per_image / (MERGE * MERGE))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn processor() -> ImageProcessor {
        ImageProcessor::load(
            ImageSettings::PatchMerge(PatchMergeImageSettings {
                patch_size: 14,
                min_pixels: 3136,
                max_pixels: 451584,
                image_mean: [0.48145466, 0.4578275, 0.40821073],
                image_std: [0.26862954, 0.26130258, 0.27577711],
                image_token: "image".into(),
                start_token: "start".into(),
                end_token: "end".into(),
            }),
            ImageLimits::default(),
        )
        .unwrap()
    }

    #[test]
    fn patch_geometry_and_duplicate_frames() {
        let processor = processor();
        assert_eq!(processor.geometry(672, 672).unwrap().patches, 2304);
        assert_eq!(processor.geometry(1, 1).unwrap().grid_thw, [1, 4, 4]);
        assert_eq!(processor.geometry(1008, 672).unwrap().grid_thw, [1, 38, 58]);
        let image =
            RgbImage::new(56, 56, (0..56 * 56 * 3).map(|x| (x % 256) as u8).collect()).unwrap();
        let images = processor.process(&[image]).unwrap();
        assert_eq!(images.pixel_values.len(), 16 * 1176);
        assert_eq!(&images.position_ids[..4], &[[0, 0], [0, 1], [1, 0], [1, 1]]);
        assert_eq!(images.cu_seqlens, [0, 16]);
        for patch in images.pixel_values.chunks_exact(1176) {
            for channel in patch.chunks_exact(392) {
                assert_eq!(&channel[..196], &channel[196..]);
            }
        }
        assert!((images.pixel_values[0] + 0.48145466 / 0.26862954).abs() < 1e-6);
    }
    #[test]
    fn native_pixels_match_canonical_torchvision_processor() {
        let python = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.venv/bin/python");
        if !python.is_file() {
            return;
        }
        let script = r#"
import sys, struct, torch
from transformers.models.minimax_m3_vl.image_processing_minimax_m3_vl import MiniMaxM3VLImageProcessor
image=(torch.arange(37*91*3,dtype=torch.int64)%256).to(torch.uint8).view(37,91,3).permute(2,0,1)
result=MiniMaxM3VLImageProcessor()(image,return_tensors='pt')
sys.stdout.buffer.write(struct.pack('<qqq',*result['image_grid_thw'][0].tolist()))
sys.stdout.buffer.write(result['pixel_values'].contiguous().numpy().tobytes())
"#;
        let reference = std::process::Command::new(python)
            .args(["-c", script])
            .output()
            .unwrap();
        assert!(
            reference.status.success(),
            "{}",
            String::from_utf8_lossy(&reference.stderr)
        );
        let image =
            RgbImage::new(91, 37, (0..37 * 91 * 3).map(|x| (x % 256) as u8).collect()).unwrap();
        let actual = processor().process(&[image]).unwrap();
        let grid: Vec<i64> = reference.stdout[..24]
            .chunks_exact(8)
            .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
            .collect();
        assert_eq!(actual.geometry[0].grid_thw.as_slice(), grid.as_slice());
        let pixels: Vec<f32> = reference.stdout[24..]
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        assert_eq!(actual.pixel_values.len(), pixels.len());
        for (i, (a, b)) in actual.pixel_values.iter().zip(pixels).enumerate() {
            assert_eq!(*a, b, "pixel {i}");
        }
    }

    #[test]
    fn envelope_expands_image_placeholders_and_rejects_mismatches() {
        use crate::frontend::{Asset, FrontendAssets};
        use sha2::{Digest, Sha256};
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-envelope-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_special_tokens(
                [
                    "<|image|>",
                    "<|image>",
                    "<image|>",
                    "]<]image[>[",
                    "]<]start of image[>[",
                    "]<]end of image[>[",
                ]
                .map(|text| tokenizers::AddedToken::from(text, true)),
            )
            .unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset("tokenizer.json", tokenizer.to_string(false).unwrap().as_bytes()),
                tokens: Default::default(),
                chat_template: Some(asset(
                    "chat_template.jinja",
                    b"{% mark %}{{ messages[0].content }}",
                )),
            },
            Default::default(),
        )
        .unwrap();
        std::fs::remove_dir_all(&root).unwrap();

        for (image_tok, start_tok, end_tok) in [
            ("<|image|>", "<|image>", "<image|>"),
            ("]<]image[>[", "]<]start of image[>[", "]<]end of image[>["),
        ] {
            let envelope = Envelope::load(image_tok.into(), start_tok.into(), end_tok.into()).unwrap();
            let prompt = format!("A {image_tok} B {image_tok} C");
            let prompt_ids = frontend.encode(&prompt, false).unwrap();
            let processed = ProcessedImages {
                geometry: vec![
                    ImageGeometry { height: 48, width: 48, grid_thw: [1, 3, 3], patches: 9, tokens: 2 },
                    ImageGeometry { height: 48, width: 48, grid_thw: [1, 3, 3], patches: 9, tokens: 3 },
                ],
                ..Default::default()
            };
            let expanded = envelope.expand(&frontend, &prompt_ids, &processed).unwrap();
            let img_id = frontend.encode(image_tok, false).unwrap()[0];
            let start_id = frontend.encode(start_tok, false).unwrap()[0];
            let end_id = frontend.encode(end_tok, false).unwrap()[0];
            assert_eq!(expanded.token_ids.iter().filter(|id| **id == img_id).count(), 5);
            assert_eq!(expanded.token_ids.iter().filter(|id| **id == start_id).count(), 2);
            assert_eq!(expanded.token_ids.iter().filter(|id| **id == end_id).count(), 2);
            assert_eq!(expanded.mm_token_type_ids.iter().filter(|kind| **kind == 1).count(), 5);
            // Placeholder count mismatch fails cleanly.
            assert!(envelope.expand(&frontend, &prompt_ids, &ProcessedImages::default()).is_err());
        }

        // Duplicate or empty tokens fail load; multi-token marker fails expand.
        assert!(Envelope::load("".into(), "<|image>".into(), "<image|>".into()).is_err());
        assert!(Envelope::load("<|image|>".into(), "<|image|>".into(), "<image|>".into()).is_err());
        let bad = Envelope::load("ab".into(), "<|image>".into(), "<image|>".into()).unwrap();
        assert!(bad.expand(&frontend, &[], &ProcessedImages::default()).is_err());
    }

    #[test]
    fn max_envelope_tokens_bounds_downscale_clamp_and_upscale_ceil() {
        let make = |min_pixels: usize, max_pixels: usize, max_patches: usize| {
            ImageProcessor::load(
                ImageSettings::PatchMerge(PatchMergeImageSettings {
                    patch_size: 14,
                    min_pixels,
                    max_pixels,
                    image_mean: [0.5, 0.5, 0.5],
                    image_std: [0.5, 0.5, 0.5],
                    image_token: "<|image|>".into(),
                    start_token: "<|image>".into(),
                    end_token: "<image|>".into(),
                }),
                ImageLimits {
                    patches_per_feature: 4,
                    max_patches_per_image: max_patches,
                    max_total_patches: max_patches,
                    ..ImageLimits::default()
                },
            )
            .unwrap()
        };

        // MiniMax canonical settings remain 576 feature tokens.
        let minimax = make(3136, 451_584, 2304);
        assert_eq!(minimax.max_image_tokens(), Some(576));

        // Downscale short-side clamp: 6000x30 -> 28x4480 -> 160 tokens <= max_image_tokens.
        let clamp_case = make(3136, 100_352, 4096);
        let g_clamp = clamp_case.geometry(6000, 30).unwrap();
        assert_eq!(g_clamp.tokens, 160);
        assert!(clamp_case.max_image_tokens().unwrap() >= g_clamp.tokens);

        // Upscale ceil overshoot: 1x200 -> 56x8372 -> 598 tokens <= max_image_tokens.
        let upscale_case = make(350_000, 451_584, 4096);
        let g_up = upscale_case.geometry(1, 200).unwrap();
        assert_eq!(g_up.tokens, 598);
        assert!(upscale_case.max_image_tokens().unwrap() >= g_up.tokens);

        // Tiny max_pixels still accounts for the 1-token (28x28) minimum.
        let tiny_case = make(1, 195, 4096);
        let g_tiny = tiny_case.geometry(1, 1).unwrap();
        assert_eq!(g_tiny.tokens, 1);
        assert!(tiny_case.max_image_tokens().unwrap() >= g_tiny.tokens);

        // When min_pixels <= factor*factor (28*28 = 784), upscaling is unreachable -> 14, not 16.
        let flat_min = make(784, 784, 64);
        assert_eq!(flat_min.max_image_tokens(), Some(14));
    }
}
