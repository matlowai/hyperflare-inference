/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

#[kani::proof]
#[kani::unwind(8)]
fn partial_marker_ascii_matches_oracle() {
    const MARKERS: [&str; 3] = ["</t>", "\n</t>", "<T>"];
    let raw: [u8; 6] = kani::any();
    let mut i = 0;
    while i < raw.len() {
        kani::assume(raw[i] < 0x80);
        i += 1;
    }
    let len = usize::from(kani::any::<u8>());
    kani::assume(len <= raw.len());
    // SAFETY: Every byte in `raw` is ASCII (`< 0x80`), so every slice is valid UTF-8.
    let text = unsafe { std::str::from_utf8_unchecked(&raw[..len]) };

    let hold = partial_marker(text, &MARKERS);

    let mut expected = 0usize;
    for marker in MARKERS {
        let mut k = 1;
        while k < marker.len() {
            if text.ends_with(&marker[..k]) && k > expected {
                expected = k;
            }
            k += 1;
        }
    }

    assert_eq!(hold, expected);
    assert!(hold <= len);
    assert!(text.is_char_boundary(len - hold));
    kani::cover!(hold > 0, "nonzero partial prefix");
    kani::cover!(hold == 0, "no partial prefix");
}

#[kani::proof]
#[kani::unwind(8)]
fn partial_marker_utf8_preserves_char_boundaries() {
    const MARKERS: [&str; 2] = ["<α>", "<世>"];
    const SAMPLES: [&str; 8] = ["", "<", "<α", "<世", "x<α", "α<世", "<α>", "世<"];
    let idx = usize::from(kani::any::<u8>()) % SAMPLES.len();
    let text = SAMPLES[idx];

    let hold = partial_marker(text, &MARKERS);

    let mut expected = 0usize;
    for marker in MARKERS {
        let mut k = 1;
        while k < marker.len() {
            if marker.is_char_boundary(k) && text.ends_with(&marker[..k]) && k > expected {
                expected = k;
            }
            k += 1;
        }
    }

    assert_eq!(hold, expected);
    assert!(hold <= text.len());
    assert!(text.is_char_boundary(text.len() - hold));
    kani::cover!(hold >= 3, "multibyte utf8 partial prefix held");
}

struct SymbolicDialect;
impl ToolDialect for SymbolicDialect {
    const NAME: &'static str = "s";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<T";
    const CLOSE: &'static str = "T>";

    fn parse(_: &str, _: &[Value]) -> Result<Vec<(String, String)>> {
        Err("bad".into())
    }

    fn parse_eos(_: &str, _: &[Value]) -> Result<Vec<(String, String)>> {
        Err("bad".into())
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn tagged_tools_eos_decision_enforces_termination_and_confirmation() {
    let cause = match kani::any::<u8>() % 5 {
        0 => Termination::Eos,
        1 => Termination::OutputLimit,
        2 => Termination::UserStop,
        3 => Termination::Cancelled,
        _ => Termination::ExecutionError,
    };
    let confirmed: bool = kani::any();
    let in_json_string: bool = kani::any();
    let in_value: bool = kani::any();

    let tools = TaggedTools::<SymbolicDialect> {
        dialect: std::marker::PhantomData,
        buffer: String::new(),
        close: String::new(),
        search_from: 0,
        in_json_string,
        in_value,
        escaped: kani::any(),
        confirmed,
        outer_closed: kani::any(),
        tools: Arc::from([]),
        index: kani::any(),
    };

    let decision = tools.eos_decision(cause);
    let expected = if cause != Termination::Eos {
        EosDecision::Omit
    } else if !confirmed || in_json_string || in_value {
        EosDecision::Reject
    } else {
        EosDecision::ParseEos
    };
    assert_eq!(decision, expected);
    kani::cover!(decision == EosDecision::Omit, "non-eos omits");
    kani::cover!(
        cause == Termination::Eos && !confirmed && !in_json_string && !in_value,
        "unconfirmed rejected at eos"
    );
    kani::cover!(
        cause == Termination::Eos && confirmed && in_json_string && !in_value,
        "unclosed json string rejected at eos"
    );
    kani::cover!(
        cause == Termination::Eos && confirmed && !in_json_string && in_value,
        "unclosed argument value rejected at eos"
    );
    kani::cover!(decision == EosDecision::ParseEos, "confirmed eos parses");
    // Isolate borrowed `eos_decision` from `Arc<[serde_json::Value]>` drop unwinding.
    std::mem::forget(tools);
}

#[kani::proof]
#[kani::unwind(4)]
fn select_candidate_picks_earliest_closer_and_tracks_outer_closed() {
    let buf_len: usize = kani::any();
    let outer_len: usize = kani::any();
    let inner_len: usize = kani::any();
    kani::assume(buf_len <= 1024 * 1024);
    kani::assume((1..=64).contains(&outer_len));
    kani::assume((1..=64).contains(&inner_len));

    let has_outer: bool = kani::any();
    let has_inner: bool = kani::any();
    let outer_at: usize = kani::any();
    let inner_at: usize = kani::any();
    kani::assume(!has_outer || (outer_len <= buf_len && outer_at <= buf_len - outer_len));
    kani::assume(!has_inner || (inner_len <= buf_len && inner_at <= buf_len - inner_len));
    // Distinct non-prefix outer and inner closing markers cannot start at the same byte.
    kani::assume(!(has_outer && has_inner && outer_at == inner_at));

    let outer = has_outer.then_some(outer_at);
    let inner = has_inner.then_some(inner_at);
    let result = select_candidate(outer, outer_len, inner, inner_len);

    match (outer, inner) {
        (None, None) => assert_eq!(result, None),
        (Some(o), None) => assert_eq!(result, Some((o, o + outer_len, true))),
        (None, Some(i)) => assert_eq!(result, Some((i + inner_len, i + inner_len, false))),
        (Some(o), Some(i)) if i < o => {
            assert_eq!(result, Some((i + inner_len, i + inner_len, false)));
            kani::cover!(true, "inner closer precedes outer closer");
        }
        (Some(o), Some(_)) => {
            assert_eq!(result, Some((o, o + outer_len, true)));
            kani::cover!(true, "outer closer precedes inner closer");
        }
    }
    if let Some((end, consumed, outer_closed)) = result {
        assert!(end <= consumed);
        assert!(consumed <= buf_len);
        assert_eq!(outer_closed, end < consumed);
    }
}

#[kani::proof]
#[kani::unwind(8)]
fn miss_search_cursor_preserves_split_closers_and_char_boundaries() {
    const SAMPLES: [&str; 6] = ["", "a", "abcdef", "aé世界b", "αβγδε", "1234567890"];
    let idx = usize::from(kani::any::<u8>()) % SAMPLES.len();
    let buffer = SAMPLES[idx];
    let search_from: usize = kani::any();
    let max_close: usize = kani::any();
    kani::assume(search_from <= buffer.len());
    kani::assume(buffer.is_char_boundary(search_from));
    kani::assume(max_close <= 16);

    let next = miss_search_cursor(buffer, search_from, max_close);

    assert!(next >= search_from);
    assert!(next <= buffer.len());
    assert!(buffer.is_char_boundary(next));
    // Any closing tag of length <= max_close starting at pos < next fits inside buffer
    // (so if a closer was absent in buffer[search_from..], no split closer can start before next).
    if next > search_from && max_close > 0 {
        assert!(next - 1 + max_close <= buffer.len());
    }
    if buffer.len() >= max_close {
        assert!(buffer.len() - next <= max_close + 2);
    }
    kani::cover!(next > search_from, "cursor advances on miss");
    kani::cover!(next == search_from, "cursor stays monotonic when suffix is short");
}
