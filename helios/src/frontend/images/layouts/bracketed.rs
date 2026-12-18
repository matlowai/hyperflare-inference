/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Expand image envelopes and attach linear feature indices to image tokens.

use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        Frontend, RenderedPrompt,
        images::{ImageDescription, ImageProcessor, patch_merge::ResolvedEnvelope},
    },
    model::{PreparedInput, PromptData, contract::ImageTokenLayout},
};

fn resolve_layout_envelope(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    image_tokens: Option<&ImageTokenLayout>,
) -> Result<Option<(ResolvedEnvelope, bool)>> {
    if let Some(layout) = image_tokens
        && let Some(span) = layout.span.as_ref()
    {
        if layout.feature_token == span.start_token
            || layout.feature_token == span.end_token
            || span.start_token == span.end_token
        {
            return Err("bracketed image envelope token IDs must be distinct".into());
        }
        return Ok(Some((
            ResolvedEnvelope {
                image_id: layout.feature_token,
                start_id: span.start_token,
                end_id: span.end_token,
            },
            true,
        )));
    }
    processor
        .map(|processor| Ok((processor.resolve_envelope(frontend)?, false)))
        .transpose()
}

pub(crate) fn prepare_input(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
    image_tokens: Option<&ImageTokenLayout>,
) -> Result<PreparedInput> {
    let resolved = resolve_layout_envelope(frontend, processor, image_tokens)?;
    if images.is_empty() {
        if let Some((envelope, _)) = resolved
            && rendered.token_ids.contains(&envelope.image_id)
        {
            return Err("image placeholder count does not match input images".into());
        }
        return Ok(PreparedInput {
            tokens: rendered.token_ids.clone(),
            data: PromptData {
                vision_token_indices: vec![-1; rendered.token_ids.len()],
                ..Default::default()
            },
            conditioning: vec![],
            token_expansions: vec![],
            conditioned_inputs: vec![],
        });
    }
    let processor = processor.ok_or("image processing is unavailable")?;
    let (envelope, atomic_spans) = resolved.expect("some processor yields resolved envelope");
    let processed = processor.describe_inputs(images)?;
    let placeholders = rendered
        .token_ids
        .iter()
        .filter(|id| **id == envelope.image_id)
        .count();
    if placeholders != images.len() {
        return Err("image placeholder count does not match input images".into());
    }
    let extra: usize = processed.geometry.iter().map(|g| g.tokens + 1).sum();
    let total = rendered.token_ids.len() + extra;
    let mut tokens = Vec::with_capacity(total);
    let mut indices = Vec::with_capacity(total);
    let mut conditioning = Vec::with_capacity(images.len());
    let mut token_expansions = Vec::with_capacity(images.len());
    let mut spans = Vec::with_capacity(if atomic_spans { images.len() } else { 0 });
    let mut image = 0usize;
    let mut feature = 0i32;
    for (source_index, &id) in rendered.token_ids.iter().enumerate() {
        if id != envelope.image_id {
            tokens.push(id);
            indices.push(-1);
            continue;
        }
        let count = processed.geometry[image].tokens;
        if count == 0 {
            return Err("processed image has no prompt features".into());
        }
        let start_pos = tokens.len();
        tokens.push(envelope.start_id);
        indices.push(-1);
        tokens.extend(std::iter::repeat_n(envelope.image_id, count));
        indices.extend(feature..feature + count as i32);
        tokens.push(envelope.end_id);
        indices.push(-1);
        if atomic_spans {
            spans.push(start_pos..start_pos + count + 2);
        }
        conditioning.push(ConditioningEvent {
            position: (if atomic_spans { start_pos } else { start_pos + 1 }) as u64,
            identity: images[image].identity,
        });
        token_expansions.push((source_index, count + 1));
        feature += count as i32;
        image += 1;
    }
    Ok(PreparedInput {
        token_expansions,
        tokens,
        data: PromptData {
            vision_token_indices: indices,
            spans,
            ..Default::default()
        },
        conditioning,
        conditioned_inputs: vec![],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::{
        Asset, FrontendAssets,
        images::{ImageLimits, ImageSettings, PatchMergeImageSettings, RgbImage},
    };
    use sha2::{Digest, Sha256};
    use std::{fs, path::PathBuf};

    #[test]
    fn checkpoint_image_envelopes_preserve_feature_order() {
        let Some(snapshot) = std::env::var_os("FLARE_MINIMAX_M3_SNAPSHOT").map(PathBuf::from) else {
            return;
        };
        if !snapshot.join("tokenizer.json").is_file() {
            return;
        }
        let asset = |name: &str| {
            let path = snapshot.join(name);
            Asset {
                sha256: format!("{:x}", Sha256::digest(fs::read(&path).unwrap())),
                path,
                range: None,
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset("tokenizer.json"),
                tokens: crate::frontend::test_support::tokens(&asset("tokenizer_config.json"))
                    .unwrap(),
                chat_template: Some({
                    let path = crate::template_fixtures::path("minimax_m3", "chat_template");
                    Asset { sha256: format!("{:x}", Sha256::digest(fs::read(&path).unwrap())), path, range: None }
                }),
            },
            Default::default(),
        )
        .unwrap();
        let processor = ImageProcessor::load(
            ImageSettings::PatchMerge(PatchMergeImageSettings {
                patch_size: 14,
                min_pixels: 3136,
                max_pixels: 451584,
                image_mean: [0.48145466, 0.4578275, 0.40821073],
                image_std: [0.26862954, 0.26130258, 0.27577711],
                image_token: "]<]image[>[".into(),
                start_token: "]<]start of image[>[".into(),
                end_token: "]<]end of image[>[".into(),
            }),
            ImageLimits::default(),
        )
        .unwrap();
        let rendered = frontend.render_chat(&[serde_json::json!({"role":"user", "content":[
            {"type":"text", "text":"Compare "}, {"type":"image"}, {"type":"text", "text":" and "}, {"type":"image"} ]})],
            serde_json::json!({"add_generation_prompt":true}).as_object().unwrap()).unwrap();
        let images = vec![
            RgbImage::new(56, 56, vec![0; 56 * 56 * 3]).unwrap(),
            RgbImage::new(672, 672, vec![255; 672 * 672 * 3]).unwrap(),
        ];
        let images = images.iter().map(|image| processor.describe_image(image).unwrap()).collect::<Vec<_>>();
        let prepared = prepare_input(&frontend, Some(&processor), &rendered, &images, None).unwrap();
        assert_eq!(
            prepared.tokens.iter().filter(|id| **id == 200025).count(),
            580
        );
        assert_eq!(prepared.conditioning.len(), 2);
        assert_eq!(
            prepared
                .data
                .vision_token_indices
                .iter()
                .copied()
                .filter(|i| *i >= 0)
                .collect::<Vec<_>>(),
            (0..580).collect::<Vec<_>>()
        );
        let start = frontend.encode("]<]start of image[>[", false).unwrap()[0];
        let end = frontend.encode("]<]end of image[>[", false).unwrap()[0];
        for (event, count) in prepared.conditioning.iter().zip([4usize, 576]) {
            let p = event.position as usize;
            assert_eq!(prepared.tokens[p - 1], start);
            assert_eq!(prepared.tokens[p + count], end);
            assert!(prepared.tokens[p..p + count].iter().all(|id| *id == 200025));
        }
        assert!(prepare_input(&frontend, Some(&processor), &rendered, &[], None).is_err());
    }
}
