/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::protocol::{Encoder, Frame, PromptUsage, Protocol};
use super::*;
use futures_util::StreamExt;
use std::{io::Read, task::Poll};

struct EphemeralViewGuard {
    model: Arc<ModelRuntime>,
    checkpoint_id: Option<String>,
    cached_manifest: bool,
}

impl Drop for EphemeralViewGuard {
    fn drop(&mut self) {
        if let Some(handle) = self.checkpoint_id.take() {
            if self.cached_manifest {
                self.model.kv_release_manifest_view(handle);
            } else {
                self.model.kv_release_view(handle);
            }
        }
    }
}

pub(super) fn error(
    protocol: Protocol,
    status: StatusCode,
    message: impl std::fmt::Display,
) -> Response {
    (status, Json(protocol.error(status, message))).into_response()
}
pub(super) async fn no_websocket() -> Response {
    error(
        Protocol::Responses,
        StatusCode::BAD_REQUEST,
        "GET /v1/responses and WebSocket transport are not supported; use POST /v1/responses with HTTP JSON or SSE",
    )
}
fn failure_response(state: &HttpState, protocol: Protocol, failure: Error) -> Response {
    let mut body = protocol.failure(&failure);
    let (status, message) = rejection_details(state, failure);
    body["error"]["message"] = message.into();
    (status, Json(body)).into_response()
}
fn rejection(
    state: &HttpState,
    protocol: Protocol,
    id: &str,
    stage: &str,
    failure: Error,
) -> Response {
    if state.log_to_stderr { log_failure(id, stage, &failure); }
    with_request_id(failure_response(state, protocol, failure), id)
}
fn with_request_id(mut response: Response, id: &str) -> Response {
    response
        .headers_mut()
        .insert("x-request-id", id.parse().unwrap());
    response
}
fn log_failure(id: &str, stage: &str, failure: &Error) {
    eprintln!("{}", failure_log(SystemTime::now(), id, stage, failure));
}
fn failure_log(at: SystemTime, id: &str, stage: &str, failure: &Error) -> String {
    format!(
        "[{}] request_id={id} stage={stage} code={} message={:?}",
        httpdate::fmt_http_date(at),
        error_code(failure),
        failure.to_string(),
    )
}

fn rejection_details(state: &HttpState, failure: Error) -> (StatusCode, String) {
    let hint = match &failure {
        Error::Admission(AdmissionError::Context(_)) => &state.context_hint,
        Error::Admission(AdmissionError::Capacity(_)) => &state.capacity_hint,
        _ => "",
    };
    let message = if hint.is_empty() {
        failure.to_string()
    } else {
        format!("{failure}; {hint}")
    };
    (status(&failure), message)
}
fn decode_json_body(
    bytes: &[u8],
    encoding: &str,
    limit: usize,
) -> std::result::Result<(Value, Vec<u8>), (StatusCode, String)> {
    let invalid = |e: std::io::Error| {
        (
            StatusCode::BAD_REQUEST,
            format!("invalid compressed request: {e}"),
        )
    };
    let reader: Box<dyn Read + '_> = match encoding {
        "" | "identity" => Box::new(bytes),
        "gzip" => Box::new(flate2::read::MultiGzDecoder::new(bytes)),
        "deflate" => Box::new(flate2::read::ZlibDecoder::new(bytes)),
        "br" => Box::new(brotli::Decompressor::new(bytes, 4096)),
        "zstd" => {
            let mut reader = zstd::stream::read::Decoder::new(bytes).map_err(invalid)?;
            reader.window_log_max(25).map_err(invalid)?;
            Box::new(reader)
        }
        _ => {
            return Err((
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported Content-Encoding".into(),
            ));
        }
    };
    let mut decoded = Vec::new();
    reader
        .take(limit as u64 + 1)
        .read_to_end(&mut decoded)
        .map_err(invalid)?;
    if decoded.len() > limit {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            "decoded request exceeds body limit".into(),
        ));
    }
    let body = serde_json::from_slice(&decoded).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            format!("invalid JSON request: {e}"),
        )
    })?;
    Ok((body, decoded))
}

pub(super) fn decode_body(
    bytes: &[u8],
    encoding: &str,
    limit: usize,
) -> std::result::Result<Value, (StatusCode, String)> {
    decode_json_body(bytes, encoding, limit).map(|(body, _)| body)
}

fn decode_request(
    protocol: Protocol,
    bytes: &[u8],
    encoding: &str,
    limit: usize,
    count: bool,
) -> std::result::Result<protocol::Decoded, PreparationError> {
    let (body, decoded_bytes) = decode_json_body(bytes, encoding, limit)
        .map_err(|(status, message)| PreparationError::Http(status, message))?;
    let mut decoded = protocol::decode(protocol, body, count).map_err(preparation_error)?;
    if decoded.request.tools.iter().any(|tool| tool.strict) {
        protocol::attach_raw_strict_tool_parameters(
            protocol,
            &decoded_bytes,
            &mut decoded.request.tools,
        )
        .map_err(preparation_error)?;
    }
    Ok(decoded)
}
enum PreparationError {
    Http(StatusCode, String),
    Failure(Error),
}

fn preparation_error(error: Error) -> PreparationError {
    match error {
        Error::Admission(AdmissionError::Invalid(_)) => {
            PreparationError::Http(StatusCode::BAD_REQUEST, error.to_string())
        }
        Error::Admission(_) => PreparationError::Failure(error),
        other => PreparationError::Http(StatusCode::BAD_REQUEST, other.to_string()),
    }
}

enum Delivery {
    Frame(Frame),
    Complete(Value),
    Failed(Error, Frame),
}

pub(super) async fn generate(
    State(state): State<Arc<HttpState>>,
    Extension(ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    let admitted_at = request.extensions().get::<super::AdmittedAt>().map(|at| at.0).unwrap_or_else(Instant::now);
    let mut first_response = state.first_response.observe(admitted_at);
    let ingress_ns = observation::monotonic_ns();
    let protocol = Protocol::from_path(request.uri().path());
    let count = request.uri().path() == "/v1/messages/count_tokens";
    let metric = if count {
        4
    } else {
        match protocol {
            Protocol::Chat => 0,
            Protocol::Completions => 1,
            Protocol::Messages => 2,
            Protocol::Responses => 3,
        }
    };
    state.model.metrics().http_requests[metric].fetch_add(1, Ordering::Relaxed);

    if protocol == Protocol::Messages
        && request
            .headers()
            .get("anthropic-version")
            .and_then(|v| v.to_str().ok())
            != Some("2023-06-01")
    {
        return error(
            protocol,
            StatusCode::BAD_REQUEST,
            "anthropic-version must be 2023-06-01",
        );
    }
    let encoding = request
        .headers()
        .get("content-encoding")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("identity")
        .to_owned();
    let bytes = match tokio::time::timeout(
        std::time::Duration::from_secs(60),
        axum::body::to_bytes(request.into_body(), state.max_body_bytes),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(e)) => return error(protocol, StatusCode::PAYLOAD_TOO_LARGE, e),
        Err(_) => {
            return error(
                protocol,
                StatusCode::REQUEST_TIMEOUT,
                "request body read timed out",
            );
        }
    };
    let permit = match state.frontend_slots.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => {
            return error(
                protocol,
                StatusCode::SERVICE_UNAVAILABLE,
                "native frontend is shutting down",
            );
        }
    };
    let prepare_state = state.clone();
    let preparation_ingress = ingress.clone();
    let preparation = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _ingress = preparation_ingress;
        let mut decoded =
            decode_request(protocol, &bytes, &encoding, prepare_state.max_body_bytes, count)?;
        if protocol != Protocol::Completions {
            decoded.request.options.thinking_budget =
                decoded.request.options.thinking_budget.or(prepare_state
                    .thinking_token_budget
                    .map(|tokens| super::inference::ThinkingBudget::Required(u64::from(tokens))));
        }
        let tool_grammars = decoded
            .request
            .tools
            .iter()
            .filter_map(|tool| {
                tool.grammar.as_ref().map(|grammar| {
                    prepare_state
                        .grammar
                        .compile_text(&grammar.syntax, &grammar.source)
                        .map(|compiled| (tool.native_name(), compiled))
                        .map_err(preparation_error)
                })
            })
            .collect::<std::result::Result<std::collections::HashMap<_, _>, _>>()?;
        let size = decoded
            .request
            .generation_count()
            .map_err(preparation_error)?;
        if size > prepare_state.ingress_capacity {
            return Err(PreparationError::Http(
                StatusCode::BAD_REQUEST,
                format!(
                    "generation group of {size} exceeds capacity {}",
                    prepare_state.ingress_capacity
                ),
            ));
        }
        let extra = if size > 1 {
            Some(
                prepare_state
                    .ingress_slots
                    .clone()
                    .try_acquire_many_owned((size - 1) as u32)
                    .map_err(|_| {
                        PreparationError::Http(
                            StatusCode::TOO_MANY_REQUESTS,
                            "native generation admission is full".into(),
                        )
                    })?,
            )
        } else {
            None
        };
        let strict_validators = request::compile_strict_validators_requiring_raw(
            &prepare_state.grammar,
            &decoded.request,
        )
        .map_err(preparation_error)?;
        let mut prepared = Vec::with_capacity(size);
        for index in 0..size {
            prepared.push(
                request::prepare_validated_inference(
                    &prepare_state.frontend,
                    prepare_state.images.as_deref(),
                    &prepare_state.grammar,
                    prepare_state.model.config(),
                    &decoded.request,
                    index,
                    count,
                    prepare_state.model.input_store(),
                )
                .map_err(preparation_error)?,
            );
        }
        Ok((decoded, prepared, extra, tool_grammars, strict_validators))
    })
    .await;
    let (decoded, prepared, extra, tool_grammars, strict_validators) = match preparation {
        Ok(Ok(v)) => v,
        Ok(Err(PreparationError::Http(status, message))) => return error(protocol, status, message),
        Ok(Err(PreparationError::Failure(failure))) => {
            return failure_response(&state, protocol, failure);
        }
        Err(e) => return error(protocol, StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    if count {
        return Json(json!({"input_tokens":prepared[0].prompt.tokens.len()})).into_response();
    }
    let mut prompt_usage: Vec<PromptUsage> = prepared
        .iter()
        .step_by(decoded.request.choices)
        .map(|p| PromptUsage {
            tokens: p.prompt.tokens.len(),
            image_tokens: p.prompt.conditioned_inputs.iter()
                .map(|input| input.geometry.tokens).sum(),
        })
        .collect();
    let base_tail_tokens: Vec<usize> = prompt_usage.iter().map(|u| u.tokens).collect();
    let observation = decoded.observation;
    let continuous_usage = decoded.stream && observation.continuous_usage
        && matches!(protocol, Protocol::Chat | Protocol::Completions);
    let ingress_ns = observation.timestamps.then_some(ingress_ns);
    let prompt_ids = observation
        .token_ids
        .then(|| prepared[0].prompt.tokens.clone());
    let size = prepared.len();
    // Only worker-requested telemetry may supply logprobs to a plain text decoder.
    let internal_logprobs: Vec<_> = prepared.iter().map(|p| p.prompt.internal_logprobs).collect();
    let mut configs = vec![];
    let mut echoes = vec![];
    let mut prompts = vec![];
    let mut zero = vec![];
    let mut echo_chars = vec![];
    for (i, p) in prepared.into_iter().enumerate() {
        configs.push(p.output);
        if decoded.request.options.prompt_logprobs.is_some() {
            echo_chars.push(if decoded.echo { p.echo.chars().count() } else { 0 });
        }
        echoes.push(p.echo);
        if p.prompt.max_new_tokens == 0 && !p.prompt.prompt_logprobs {
            zero.push(i);
        } else {
            prompts.push(p.prompt);
        }
    }
    let prefix = match protocol {
        Protocol::Chat => "chatcmpl",
        Protocol::Completions => "cmpl",
        Protocol::Messages => "msg",
        Protocol::Responses => "resp",
    };
    let id = format!(
        "{prefix}-{:016x}-{}",
        state.run,
        state.ids.fetch_add(1, Ordering::Relaxed)
    );
    // Inline View Mount (`kvlink_brick_ids`): atomically compose + pin an ephemeral view
    // inside the worker right before scheduling, eliminating mount->chat eviction races
    // and auto-culling the view at `refcount == 0` when `ephemeral_view` drops.
    let ephemeral_view = if let Some(brick_ids) = decoded.request.options.kvlink_brick_ids.clone() {
        if !prompts.is_empty() {
            let mount_req = crate::kvlink::KvMountRequest {
                brick_ids,
                compose_mode: decoded
                    .request
                    .options
                    .kvlink_compose_mode
                    .clone()
                    .unwrap_or_else(|| "decay_blend".to_owned()),
                gamma: decoded.request.options.kvlink_gamma,
                gamma_gdn: decoded.request.options.kvlink_gamma_gdn,
                keystone: None,
                keystone_balance: decoded.request.options.kvlink_keystone_balance,
                keystone_anchor_brick: decoded.request.options.kvlink_keystone_anchor_brick.clone(),
                keystone_v_scale_k: decoded.request.options.kvlink_keystone_v_scale_k,
                lightning_5m: decoded.request.options.kvlink_lightning_5m.clone(),
                core_parameters: decoded.request.options.core_parameters.clone(),
            };
            let use_manifest_cache = decoded.request.options.kvlink_tail_only;
            let mounted = match if use_manifest_cache {
                state.model.kv_mount_cached_manifest(mount_req).await
            } else {
                state.model.kv_mount_ephemeral(mount_req).await
            } {
                Ok(resp) => resp,
                Err(e) => return rejection(&state, protocol, &id, "admission", e),
            };
            let mounted_tokens = mounted.total_tokens as usize;
            let max_seq = state.model.config().limits.max_sequence_tokens;
            let guard = EphemeralViewGuard {
                model: state.model.clone(),
                checkpoint_id: Some(mounted.checkpoint_id.clone()),
                cached_manifest: use_manifest_cache,
            };
            if decoded.request.options.kvlink_tail_only {
                for prompt in &mut prompts {
                    if let Err(e) =
                        request::adjust_tail_only_output_limit(prompt, mounted_tokens, max_seq)
                    {
                        return rejection(&state, protocol, &id, "admission", e);
                    }
                }
                for usage in &mut prompt_usage {
                    usage.tokens = usage.tokens.saturating_add(mounted_tokens);
                }
            }
            for prompt in &mut prompts {
                prompt.kvlink_checkpoint_id = Some(mounted.checkpoint_id.clone());
                prompt.kvlink_tail_cache = use_manifest_cache;
                prompt.skip_host_prefix_offload = true;
            }
            Some(guard)
        } else {
            None
        }
    } else {
        None
    };
    let submitted = if prompts.is_empty() {
        Ok(vec![])
    } else {
        let observation = (continuous_usage || (observation.token_ids && size == 1))
            .then_some(observation.timestamps);
        state.model.generate_for_output(prompts, observation)
    };
    let mut generation = match submitted {
        Ok(g) => g,
        Err(e) => return rejection(&state, protocol, &id, "admission", e),
    };
    if !decoded.stream
        && let Err(e) = runtime::await_admission(&mut generation).await
    {
        return rejection(&state, protocol, &id, "admission", e);
    }
    let enqueue_ns = generation.first().and_then(|g| g.enqueue_ns);
    let mut iter = generation.into_iter();
    let mut generations: Vec<Option<Generation>> = (0..size)
        .map(|i| if zero.contains(&i) { None } else { iter.next() })
        .collect();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut encoder = Encoder::new(
        protocol,
        id.clone(),
        state.response_model.clone(),
        created,
        decoded.request.choices,
        prompt_usage,
        decoded.request.tools,
        decoded.request.tool_choice,
        decoded.request.parallel_tool_calls,
        observation.include_usage,
        decoded.metadata,
    );
    encoder.set_text_format(decoded.text_format);
    encoder.set_logprobs(
        decoded.request.options.logprobs.clone(),
        state.frontend.clone(),
        decoded.stream,
    );
    if decoded.request.options.prompt_logprobs.is_some() {
        encoder.set_prompt_logprobs(decoded.request.options.prompt_logprobs, state.frontend.clone(),
            decoded.echo && decoded.request.options.logprobs.is_some(), echo_chars);
    }
    encoder.set_tool_grammars(tool_grammars);
    encoder.set_strict_validators(strict_validators);
    encoder.set_continuous_usage(continuous_usage);
    let streaming = decoded.stream;
    let stream_state = state.clone();
    let stream_id = id.clone();
    let has_inline_ephemeral_mount = ephemeral_view.is_some();
    let kvlink_tail_only = decoded.request.options.kvlink_tail_only;
    let delivery = async_stream::stream! {
        let id = stream_id;
        let state = stream_state;
        let _ingress = ingress;
        let _extra = extra;
        let _ephemeral_view = ephemeral_view;
        let mut decoders: Vec<_> = configs
            .into_iter()
            .map(|config| {
                let mut decoder = output::Decoder::<crate::output::OutputPipeline>::new(
                    &state.frontend, &state.model.config().eos_token_ids, config);
                if decoded.request.options.logprobs.is_some() { decoder.track_logprobs(&state.frontend, protocol == Protocol::Responses); }
                decoder
            })
            .collect();
        let mut raw_tokens = Vec::new();
        let mut timestamps = Vec::new();
        let mut reused_total = 0;
        let mut latest_loop_telemetry: Option<runtime::LoopTelemetrySnapshot> = None;
        // Prompt cached usage reads each prompt's first choice (`step_by(choices)`).
        // Track only representative first choices whose `first_token` is still pending.
        let mut pending_cached: Vec<usize> = if continuous_usage {
            (0..size)
                .step_by(decoded.request.choices)
                .filter(|&i| generations[i].is_some())
                .collect()
        } else {
            Vec::new()
        };
        if streaming && protocol == Protocol::Chat {
            // Chat has one choice and rejects streamed prompt logprobs, so no
            // output queue needs draining before the first raw token is ready.
            if let Some(generation) = generations[0].as_mut() {
                match generation.wait_for_first_token().await {
                    Ok(reused_prompt_tokens) => {
                        if kvlink_tail_only && !has_inline_ephemeral_mount {
                            if let Some(&tail_len) = base_tail_tokens.first() {
                                encoder.report_prompt_tokens(
                                    0,
                                    tail_len.saturating_add(reused_prompt_tokens as usize),
                                );
                            }
                        }
                        encoder.report_cached_tokens(0, reused_prompt_tokens);
                        pending_cached.clear();
                    }
                    Err(error) => {
                        decoders[0].abort(crate::output::Termination::ExecutionError);
                        generation.fail_output();
                        let frame = encoder.failure(&error);
                        yield Delivery::Failed(error, frame);
                        return;
                    }
                }
            }
        }
        for mut frame in encoder.start() {
            if let Some(ids) = &prompt_ids {
                frame.data["prompt_token_ids"] = json!(ids);
            }
            yield Delivery::Frame(frame);
        }
        for (i, echo) in echoes.into_iter().enumerate() {
            if decoded.echo && !echo.is_empty() {
                match encoder.apply(i, vec![crate::output::Event::Content(echo)]) {
                    Ok(frames) => {
                        for frame in frames {
                            yield Delivery::Frame(frame)
                        }
                    }
                    Err(e) => {
                        decoders[i].abort(crate::output::Termination::ExecutionError);
                        if let Some(generation) = &generations[i] {
                            generation.fail_output();
                        }
                        let frame = encoder.failure(&e);
                        yield Delivery::Failed(e, frame);
                        return;
                    }
                }
            }
        }
        for i in zero {
            match encoder.finish(i, crate::output::Termination::OutputLimit, 0, 0, None) {
                Ok(frames) => {
                    for frame in frames {
                        yield Delivery::Frame(frame)
                    }
                }
                Err(e) => {
                    decoders[i].abort(crate::output::Termination::ExecutionError);
                    let frame = encoder.failure(&e);
                    yield Delivery::Failed(e, frame);
                    return;
                }
            }
        }
        let mut cursor = 0;
        while generations.iter().any(Option::is_some) {
            let (index, event) = std::future::poll_fn(|cx| {
                for offset in 0..size {
                    let i = (cursor + offset) % size;
                    if let Some(generation) = &mut generations[i] {
                        match generation.events.poll_recv(cx) {
                            Poll::Ready(Some(event)) => {
                                cursor = (i + 1) % size;
                                return Poll::Ready((i, event));
                            }
                            Poll::Ready(None) => {
                                return Poll::Ready((i, GenerationEvent::Error(generation.failure())));
                            }
                            Poll::Pending => {}
                        }
                    }
                }
                Poll::Pending
            })
            .await;
            if encoder.tool_limit_reached
                && !matches!(&event, GenerationEvent::Finished { .. }
                    | GenerationEvent::AdmissionRejected(_) | GenerationEvent::Error(_))
            {
                continue;
            }
            let result = match event {
                GenerationEvent::PromptLogprobs { start, tokens, values } => encoder.prompt_logprobs(index, start, &tokens, &values),
                GenerationEvent::LogprobToken(value) => {
                    if decoded.request.options.logprobs.is_some() || !internal_logprobs[index] {
                        decoders[index]
                            .push_logprob(value)
                            .and_then(|events| encoder.apply(index, events))
                    } else {
                        decoders[index]
                            .push(value.token)
                            .and_then(|events| encoder.apply(index, events))
                    }
                }
                GenerationEvent::Token(token) => decoders[index]
                    .push(token)
                    .and_then(|events| encoder.apply(index, events)),
                GenerationEvent::Protocol(pieces) => decoders[index]
                    .push_protocol(pieces)
                    .and_then(|events| encoder.apply(index, events)),
                GenerationEvent::ObservedToken {
                    token,
                    timestamp_ns,
                } => {
                    if continuous_usage {
                        if !pending_cached.is_empty() {
                            pending_cached.retain(|&i| {
                                let Some(generation) = generations[i].as_mut() else {
                                    return false;
                                };
                                match generation.take_reused_prompt_tokens() {
                                    Some(reused) => {
                                        if kvlink_tail_only && !has_inline_ephemeral_mount {
                                            let prompt_idx = i / decoded.request.choices.max(1);
                                            if let Some(&tail_len) = base_tail_tokens.get(prompt_idx)
                                            {
                                                encoder.report_prompt_tokens(
                                                    i,
                                                    tail_len.saturating_add(reused as usize),
                                                );
                                            }
                                        }
                                        encoder.report_cached_tokens(i, reused);
                                        false
                                    }
                                    None => generation.has_pending_first_token(),
                                }
                            });
                        }
                        encoder.observe_generated_token(index);
                        encoder.report_reasoning_tokens(index, decoders[index].reasoning_tokens());
                    }
                    if observation.token_ids {
                        raw_tokens.push(token);
                        if let Some(timestamp) = timestamp_ns {
                            timestamps.push(timestamp);
                        }
                    }
                    if protocol == Protocol::Chat && observation.token_ids {
                        let mut data = super::observed_chunk(
                            &id, created, &state.response_model,
                            token, timestamp_ns, observation.include_usage);
                        if continuous_usage {
                            data["usage"] = encoder.usage_value();
                        }
                        yield Delivery::Frame(Frame {
                            event: None,
                            data,
                            done: false,
                        });
                    }
                    Ok(vec![])
                }
                GenerationEvent::LoopTelemetry {
                    snapshot,
                    stream_chunk,
                } => {
                    latest_loop_telemetry = Some(snapshot.clone());
                    if stream_chunk && streaming && protocol == Protocol::Chat {
                        yield Delivery::Frame(Frame {
                            event: None,
                            data: json!({
                                "id": id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": state.response_model,
                                "choices": [],
                                "kvlink_loop": snapshot,
                            }),
                            done: false,
                        });
                    }
                    Ok(vec![])
                }
                GenerationEvent::Finished {
                    prompt_tokens,
                    generated_tokens,
                    reused_prompt_tokens,
                    termination,
                    stop_sequence,
                    ..
                } => {
                    reused_total += reused_prompt_tokens;
                    if kvlink_tail_only {
                        encoder.report_prompt_tokens(index, prompt_tokens);
                    }
                    let result = decoders[index]
                        .finish(if encoder.tool_limit_reached { crate::output::Termination::Cancelled } else { termination })
                        .and_then(|events| encoder.apply(index, events))
                        .and_then(|mut frames| {
                            encoder.report_reasoning_tokens(
                                index,
                                decoders[index].reasoning_tokens(),
                            );
                            let mut final_frames = encoder.finish(
                                index,
                                termination,
                                generated_tokens,
                                reused_prompt_tokens,
                                stop_sequence,
                            )?;
                            if protocol == Protocol::Chat {
                                for frame in &mut final_frames {
                                    if !frame.done
                                        && frame.data["choices"][0]["finish_reason"].is_string()
                                    {
                                        observation.finish(
                                            &mut frame.data,
                                            &encoder.usage_value(),
                                            reused_prompt_tokens,
                                            (ingress_ns, enqueue_ns),
                                            true,
                                        );
                                    }
                                }
                                if let Some(loop_snap) = &latest_loop_telemetry {
                                    // Attach `kvlink_loop` to the final usage chunk when present,
                                    // otherwise to the last non-`[DONE]` chunk (the finish_reason chunk).
                                    if let Some(target_frame) = final_frames
                                        .iter_mut()
                                        .rev()
                                        .find(|frame| !frame.done)
                                    {
                                        target_frame.data["kvlink_loop"] = json!(loop_snap);
                                    }
                                }
                            }
                            frames.extend(final_frames);
                            Ok(frames)
                        });
                    if let Some(generation) = generations[index].take() {
                        match &result {
                            Ok(_) => generation.complete_output(),
                            Err(_) => generation.fail_output(),
                        }
                    }
                    result
                }
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => Err(e),
            };
            if encoder.tool_limit_reached {
                if let Some(generation) = &generations[index] {
                    generation.cancel();
                }
            }
            match result {
                Ok(frames) => {
                    for frame in frames {
                        yield Delivery::Frame(frame)
                    }
                }
                Err(e) => {
                    decoders[index].abort(crate::output::Termination::ExecutionError);
                    if let Some(generation) = &generations[index] {
                        generation.fail_output();
                    }
                    let frame = encoder.failure(&e);
                    yield Delivery::Failed(e, frame);
                    return;
                }
            }
        }
        let mut response = encoder.response();
        if protocol == Protocol::Chat {
            if let Some(ids) = prompt_ids {
                response["prompt_token_ids"] = json!(ids);
                response["choices"][0]["token_ids"] = json!(raw_tokens);
            }
            if observation.timestamps {
                response["choices"][0]["token_timestamps_ns"] = json!(timestamps);
            }
            observation.finish(
                &mut response,
                &encoder.usage_value(),
                reused_total,
                (ingress_ns, enqueue_ns),
                false,
            );
            if let Some(loop_snap) = &latest_loop_telemetry {
                response["kvlink_loop"] = json!(loop_snap);
            }
        }
        yield Delivery::Complete(response);
    };
    if streaming {
        let request_id = id.clone();
        let log_to_stderr = state.log_to_stderr;
        let events = delivery.filter_map(move |event| {
            let event = match event {
                Delivery::Frame(frame) => {
                    if super::latency::stream_text(&frame.data) { first_response.output(); }
                    Some(Ok::<_, Infallible>(frame.sse()))
                }
                Delivery::Failed(error, frame) => {
                    if log_to_stderr { log_failure(&request_id, "stream", &error); }
                    Some(Ok::<_, Infallible>(frame.sse()))
                }
                Delivery::Complete(_) => None,
            };
            std::future::ready(event)
        });
        with_request_id(
            Sse::new(events)
                .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
                .into_response(),
            &id,
        )
    } else {
        futures_util::pin_mut!(delivery);
        while let Some(event) = delivery.next().await {
            match event {
                Delivery::Complete(body) => {
                    let visible = super::latency::response_text(&body);
                    let response = with_request_id(Json(body).into_response(), &id);
                    if !visible { return response; }
                    let (parts, body) = response.into_parts();
                    let body = body.into_data_stream().map(move |chunk| {
                        if chunk.as_ref().is_ok_and(|bytes| !bytes.is_empty()) { first_response.output(); }
                        chunk
                    });
                    return Response::from_parts(parts, axum::body::Body::from_stream(body));
                }
                Delivery::Failed(e, _) => return rejection(&state, protocol, &id, "generation", e),
                _ => {}
            }
        }
        error(
            protocol,
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation ended without a response",
        )
    }
}

async fn read_kv_body(
    state: &HttpState,
    request: axum::extract::Request,
) -> std::result::Result<Value, Response> {
    let encoding = request
        .headers()
        .get(axum::http::header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("identity")
        .to_owned();
    let bytes = match tokio::time::timeout(
        std::time::Duration::from_secs(60),
        axum::body::to_bytes(request.into_body(), state.max_body_bytes),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(e)) => return Err(error(Protocol::Chat, StatusCode::PAYLOAD_TOO_LARGE, e)),
        Err(_) => {
            return Err(error(
                Protocol::Chat,
                StatusCode::REQUEST_TIMEOUT,
                "request body read timed out",
            ));
        }
    };
    decode_body(&bytes, &encoding, state.max_body_bytes)
        .map_err(|(status, message)| error(Protocol::Chat, status, message))
}

/// `POST /v1/kv/extract`: prefill and register a 64-aligned VRAM-resident `.kvb` brick.
pub(super) async fn kv_extract(
    State(state): State<Arc<HttpState>>,
    request: axum::extract::Request,
) -> Response {
    let body = match read_kv_body(&state, request).await {
        Ok(body) => body,
        Err(resp) => return resp,
    };
    let req: crate::kvlink::KvExtractRequest = match serde_json::from_value(body) {
        Ok(req) => req,
        Err(err) => {
            return error(
                Protocol::Chat,
                StatusCode::BAD_REQUEST,
                format!("invalid /v1/kv/extract payload: {err}"),
            );
        }
    };
    match state.model.kv_extract(req, &state.frontend).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

/// `POST /v1/kv/mount`: GPU-to-GPU MRoPE + GDN state composition of VRAM bricks into a synthetic checkpoint.
pub(super) async fn kv_mount(
    State(state): State<Arc<HttpState>>,
    request: axum::extract::Request,
) -> Response {
    let body = match read_kv_body(&state, request).await {
        Ok(body) => body,
        Err(resp) => return resp,
    };
    let req: crate::kvlink::KvMountRequest = match serde_json::from_value(body) {
        Ok(req) => req,
        Err(err) => {
            return error(
                Protocol::Chat,
                StatusCode::BAD_REQUEST,
                format!("invalid /v1/kv/mount payload: {err}"),
            );
        }
    };
    match state.model.kv_mount(req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

/// `POST /v1/kv/patch`: Copy-on-write page replacement on a base checkpoint.
pub(super) async fn kv_patch(
    State(state): State<Arc<HttpState>>,
    request: axum::extract::Request,
) -> Response {
    let body = match read_kv_body(&state, request).await {
        Ok(body) => body,
        Err(resp) => return resp,
    };
    let req: crate::kvlink::KvPatchRequest = match serde_json::from_value(body) {
        Ok(req) => req,
        Err(err) => {
            return error(
                Protocol::Chat,
                StatusCode::BAD_REQUEST,
                format!("invalid /v1/kv/patch payload: {err}"),
            );
        }
    };
    match state.model.kv_patch(req, &state.frontend).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

/// `GET /v1/kv/bricks`: Returns the multi-tier brick inventory, exact arena page breakdown,
/// host cache bytes/cap, and rolling 24h SSD TBW usage/cap.
pub(super) async fn kv_bricks(State(state): State<Arc<HttpState>>) -> Response {
    match state.model.kv_bricks().await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

/// `GET /v1/kv/active`: Returns currently active requests (slot, agent_id, consumed/generated
/// tokens, thinking_open, shared/private page counts) for live KV hot-swap orchestration.
pub(super) async fn kv_active(State(state): State<Arc<HttpState>>) -> Response {
    match state.model.kv_active().await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

/// `POST /v1/kv/hotswap`: Live mid-decode shared-brick hot-swap, `<kv_update>` interrupt
/// injection, and optional `<think>` history excision across one or more active agents.
pub(super) async fn kv_hotswap(
    State(state): State<Arc<HttpState>>,
    request: axum::extract::Request,
) -> Response {
    let body = match read_kv_body(&state, request).await {
        Ok(body) => body,
        Err(resp) => return resp,
    };
    let req: crate::kvlink::KvHotSwapRequest = match serde_json::from_value(body) {
        Ok(req) => req,
        Err(err) => {
            return error(
                Protocol::Chat,
                StatusCode::BAD_REQUEST,
                format!("invalid /v1/kv/hotswap payload: {err}"),
            );
        }
    };
    match state.model.kv_hotswap(req, &state.frontend).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

/// `POST /v1/kv/offload`: Offloads VRAM-resident bricks to host RAM (`MemAvailable >= 14 GiB`
/// guard) or immutable atomic `.kvb2` files on `/mnt/weights` (rolling 24h TBW guard).
pub(super) async fn kv_offload(
    State(state): State<Arc<HttpState>>,
    request: axum::extract::Request,
) -> Response {
    let body = match read_kv_body(&state, request).await {
        Ok(body) => body,
        Err(resp) => return resp,
    };
    let req: crate::kvlink::KvOffloadRequest = match serde_json::from_value(body) {
        Ok(req) => req,
        Err(err) => {
            return error(
                Protocol::Chat,
                StatusCode::BAD_REQUEST,
                format!("invalid /v1/kv/offload payload: {err}"),
            );
        }
    };
    match state.model.kv_offload(req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

/// `POST /v1/kv/reload`: Reloads RAM- or NVMe-offloaded bricks back into unaliased VRAM pages.
pub(super) async fn kv_reload(
    State(state): State<Arc<HttpState>>,
    request: axum::extract::Request,
) -> Response {
    let body = match read_kv_body(&state, request).await {
        Ok(body) => body,
        Err(resp) => return resp,
    };
    let req: crate::kvlink::KvReloadRequest = match serde_json::from_value(body) {
        Ok(req) => req,
        Err(err) => {
            return error(
                Protocol::Chat,
                StatusCode::BAD_REQUEST,
                format!("invalid /v1/kv/reload payload: {err}"),
            );
        }
    };
    match state.model.kv_reload(req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

/// `POST /v1/kv/evict`: Evicts registered VRAM, RAM, or NVMe bricks and reclaims VRAM checkpoints.
pub(super) async fn kv_evict(
    State(state): State<Arc<HttpState>>,
    request: axum::extract::Request,
) -> Response {
    let body = match read_kv_body(&state, request).await {
        Ok(body) => body,
        Err(resp) => return resp,
    };
    let req: crate::kvlink::KvEvictRequest = match serde_json::from_value(body) {
        Ok(req) => req,
        Err(err) => {
            return error(
                Protocol::Chat,
                StatusCode::BAD_REQUEST,
                format!("invalid /v1/kv/evict payload: {err}"),
            );
        }
    };
    match state.model.kv_evict(req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

/// `POST /v1/kv/register_kvb3`: Read-only fail-closed KVB3 v3.0 import into Host RAM
/// (`BrickState::Stripped`, `snapshot_slots = 0` when stripped, 0 B SSD writes).
pub(super) async fn kv_register_kvb3(
    State(state): State<Arc<HttpState>>,
    request: axum::extract::Request,
) -> Response {
    let body = match read_kv_body(&state, request).await {
        Ok(body) => body,
        Err(resp) => return resp,
    };
    let req: crate::kvlink::KvRegisterKvb3Request = match serde_json::from_value(body) {
        Ok(req) => req,
        Err(err) => {
            return error(
                Protocol::Chat,
                StatusCode::BAD_REQUEST,
                format!("invalid /v1/kv/register_kvb3 payload: {err}"),
            );
        }
    };
    match state.model.kv_register_kvb3(req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

/// `GET /v1/lora/status`: Returns live post-load in-place VRAM LoRA patcher status.
pub(super) async fn lora_status(State(state): State<Arc<HttpState>>) -> Response {
    Json(state.model.lora_status()).into_response()
}

/// `POST /v1/lora/scale`: Applies an arbitrary LoRA scale in-place to VRAM while idle
/// (`400` if no adapter loaded or non-finite scale; `409 Conflict` while requests/GPU active).
pub(super) async fn lora_scale(
    State(state): State<Arc<HttpState>>,
    request: axum::extract::Request,
) -> Response {
    let body = match read_kv_body(&state, request).await {
        Ok(body) => body,
        Err(resp) => return resp,
    };
    let req: crate::kvlink::LoraScaleRequest = match serde_json::from_value(body) {
        Ok(req) => req,
        Err(err) => {
            return error(
                Protocol::Chat,
                StatusCode::BAD_REQUEST,
                format!("invalid /v1/lora/scale payload: {err}"),
            );
        }
    };
    match state.model.lora_set_scale(req.scale).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => failure_response(&state, Protocol::Chat, err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn failure_logs_include_utc_time_request_stage_and_typed_code() {
        let error = Error::admission(AdmissionError::Capacity, "full\nretry");
        assert_eq!(
            failure_log(UNIX_EPOCH, "chatcmpl-1-2", "admission", &error),
            "[Thu, 01 Jan 1970 00:00:00 GMT] request_id=chatcmpl-1-2 stage=admission code=capacity_exhausted message=\"full\\nretry\"",
        );
    }
    #[test]
    fn compressed_bodies_share_json_and_decoded_size_limits() {
        let body = br#"{"input":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}"#;
        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gzip.write_all(body).unwrap();
        let mut deflate =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        deflate.write_all(body).unwrap();
        let mut brotli = Vec::new();
        {
            let mut writer = brotli::CompressorWriter::new(&mut brotli, 4096, 5, 22);
            writer.write_all(body).unwrap();
        }
        for (encoding, data) in [
            ("identity", body.to_vec()),
            ("gzip", gzip.finish().unwrap()),
            ("deflate", deflate.finish().unwrap()),
            ("br", brotli),
            ("zstd", zstd::stream::encode_all(&body[..], 1).unwrap()),
        ] {
            assert_eq!(
                decode_body(&data, encoding, 100).unwrap(),
                json!({"input":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"})
            );
            assert_eq!(
                decode_body(&data, encoding, 10).unwrap_err().0,
                StatusCode::PAYLOAD_TOO_LARGE
            );
        }
        assert_eq!(
            decode_body(b"{}", "unknown", 100).unwrap_err().0,
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
        assert_eq!(
            decode_body(b"not gzip", "gzip", 100).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            decode_body(b"{", "identity", 100).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test]
    async fn get_responses_returns_bad_request_with_http_json_and_sse_guidance() {
        let response = no_websocket().await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body,
            json!({
                "error": {
                    "type": "invalid_request_error",
                    "message": "GET /v1/responses and WebSocket transport are not supported; use POST /v1/responses with HTTP JSON or SSE",
                    "param": null,
                    "code": "invalid_request_error"
                }
            })
        );
    }

    #[test]
    fn preparation_error_preserves_typed_admission_errors_and_keeps_untyped_bad_requests() {
        for (input, expected_code, expected_status) in [
            (
                Error::admission(AdmissionError::Context, "prompt too long"),
                "context_length_exceeded",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Feature, "unsupported"),
                "unsupported_feature",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Grammar, "bad grammar"),
                "invalid_grammar",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Image, "bad image"),
                "invalid_image",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Capacity, "capacity full"),
                "capacity_exhausted",
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                Error::admission(AdmissionError::Unavailable, "runtime paused"),
                "server_unavailable",
                StatusCode::SERVICE_UNAVAILABLE,
            ),
        ] {
            match preparation_error(input) {
                PreparationError::Failure(failure) => {
                    assert_eq!(error_code(&failure), expected_code);
                    assert_eq!(status(&failure), expected_status);
                }
                PreparationError::Http(status, message) => {
                    panic!(
                        "expected typed failure for {expected_code}, got HTTP {status}: {message}"
                    );
                }
            }
        }
        for (input, expected_message) in [
            (
                Error::admission(AdmissionError::Invalid, "bad stop"),
                "bad stop",
            ),
            (
                Error::from("messages must be an array"),
                "messages must be an array",
            ),
        ] {
            match preparation_error(input) {
                PreparationError::Http(status, message) => {
                    assert_eq!(status, StatusCode::BAD_REQUEST);
                    assert_eq!(message, expected_message);
                    let body = Protocol::Chat.error(status, &message);
                    assert_eq!(body["error"]["code"], "invalid_request_error");
                }
                PreparationError::Failure(failure) => {
                    panic!("expected HTTP 400 invalid_request_error, got typed failure: {failure}");
                }
            }
        }
    }
    #[test]
    fn strict_raw_decimal_bounds_fail_with_http_400_on_chat_and_responses() {
        let compiler = crate::grammar::GrammarCompiler::new(
            &crate::grammar::tests::byte_tokenizer(),
            320,
            &[256, 257],
            &[],
        )
        .unwrap();

        let admit = |protocol: Protocol,
                     raw_body: &str|
         -> std::result::Result<_, PreparationError> {
            let decoded = decode_request(protocol, raw_body.as_bytes(), "identity", 65_536, false)?;
            request::compile_strict_validators_requiring_raw(&compiler, &decoded.request)
                .map_err(preparation_error)
        };

        let chat_bad = r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "ping"}},
                {
                    "type": "function",
                    "function": {
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "minimum": 0.30000000000000001}}
                        }
                    }
                }
            ]
        }"#;
        let responses_bad = r#"{
            "input": "hi",
            "tools": [
                {"type": "custom", "name": "notes", "format": {"type": "text"}},
                {
                    "type": "function",
                    "name": "quote",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["count"],
                        "properties": {"count": {"type": "integer", "minimum": 9007199254740992.5}}
                    }
                }
            ]
        }"#;
        let responses_ns_bad = r#"{
            "input": "hi",
            "tools": [{
                "type": "namespace",
                "name": "math",
                "tools": [
                    {"type": "function", "name": "noop"},
                    {
                        "type": "function",
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "maximum": -0.30000000000000001}}
                        }
                    }
                ]
            }]
        }"#;

        for (protocol, raw_body) in [
            (Protocol::Chat, chat_bad),
            (Protocol::Responses, responses_bad),
            (Protocol::Responses, responses_ns_bad),
        ] {
            match admit(protocol, raw_body) {
                Err(PreparationError::Failure(failure)) => {
                    assert_eq!(status(&failure), StatusCode::BAD_REQUEST);
                    assert_eq!(error_code(&failure), "invalid_grammar");
                }
                Err(PreparationError::Http(code, msg)) => {
                    panic!("expected typed invalid_grammar failure, got HTTP {code}: {msg}");
                }
                Ok(_) => panic!("unrepresentable raw decimal bound must be rejected"),
            }
        }

        // Mixed strict + non-strict + custom tools with exact bounds succeed.
        let chat_ok = r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "ping"}},
                {
                    "type": "function",
                    "function": {
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "minimum": 0.30}}
                        }
                    }
                }
            ]
        }"#;
        let validators = admit(Protocol::Chat, chat_ok)
            .ok()
            .expect("exact raw decimal bound must admit");
        let grammar = validators.get("quote").unwrap();
        grammar.validate(r#"{"price":0.3}"#).unwrap();
        assert!(
            grammar
                .validate(r#"{"price":0.29999999999999999}"#)
                .is_err()
        );

        // Missing raw_parameters on the HTTP compilation path fails closed with HTTP 400.
        let mut missing_raw = decode_request(
            Protocol::Chat,
            chat_ok.as_bytes(),
            "identity",
            65_536,
            false,
        )
        .ok()
        .expect("valid chat request must decode");
        missing_raw.request.tools[1].raw_parameters = None;
        let err = request::compile_strict_validators_requiring_raw(&compiler, &missing_raw.request)
            .err()
            .expect("missing raw_parameters must fail closed");
        match preparation_error(err) {
            PreparationError::Failure(failure) => {
                assert_eq!(status(&failure), StatusCode::BAD_REQUEST);
                assert_eq!(error_code(&failure), "invalid_grammar");
            }
            PreparationError::Http(code, msg) => {
                panic!("expected typed invalid_grammar failure, got HTTP {code}: {msg}");
            }
        }
    }
}
