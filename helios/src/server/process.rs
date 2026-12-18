/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Standard process series in the Prometheus text scrape.

#[cfg(any(test, target_os = "linux"))]
use {flare_eos::ProcessMetrics, std::fmt::Write};

pub(super) async fn append(text: &mut String) {
    #[cfg(target_os = "linux")]
    {
        let process = tokio::task::spawn_blocking(flare_eos::process_metrics)
            .await
            .unwrap_or_default();
        append_snapshot(text, process);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = text;
}

#[cfg(any(test, target_os = "linux"))]
fn metric(text: &mut String, name: &str, kind: &str, help: &str, value: impl std::fmt::Display) {
    let _ = writeln!(text, "# HELP {name} {help}");
    let _ = writeln!(text, "# TYPE {name} {kind}");
    let _ = writeln!(text, "{name} {value}");
}

#[cfg(any(test, target_os = "linux"))]
fn append_snapshot(text: &mut String, process: ProcessMetrics) {
    if let Some(seconds) = process.cpu_seconds {
        metric(
            text,
            "process_cpu_seconds_total",
            "counter",
            "Total user and system CPU time spent by the process.",
            seconds,
        );
    }
    if let Some(bytes) = process.resident_memory_bytes {
        metric(
            text,
            "process_resident_memory_bytes",
            "gauge",
            "Resident memory size in bytes.",
            bytes,
        );
    }
    if let Some(descriptors) = process.open_fds {
        metric(
            text,
            "process_open_fds",
            "gauge",
            "Number of open file descriptors, excluding the scrape's directory reader.",
            descriptors,
        );
    }
    if let Some(seconds) = process.start_time_seconds {
        metric(
            text,
            "process_start_time_seconds",
            "gauge",
            "Start time of the process since the Unix epoch in seconds.",
            seconds,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_series_join_the_existing_prometheus_scrape() {
        let mut text = String::from("flare_requests_completed_total 7\n");
        append_snapshot(
            &mut text,
            ProcessMetrics {
                cpu_seconds: Some(3.25),
                resident_memory_bytes: Some(28_672),
                open_fds: Some(3),
                start_time_seconds: Some(1_700_000_005.5),
            },
        );

        assert_eq!(
            text,
            concat!(
                "flare_requests_completed_total 7\n",
                "# HELP process_cpu_seconds_total Total user and system CPU time spent by the process.\n",
                "# TYPE process_cpu_seconds_total counter\n",
                "process_cpu_seconds_total 3.25\n",
                "# HELP process_resident_memory_bytes Resident memory size in bytes.\n",
                "# TYPE process_resident_memory_bytes gauge\n",
                "process_resident_memory_bytes 28672\n",
                "# HELP process_open_fds Number of open file descriptors, excluding the scrape's directory reader.\n",
                "# TYPE process_open_fds gauge\n",
                "process_open_fds 3\n",
                "# HELP process_start_time_seconds Start time of the process since the Unix epoch in seconds.\n",
                "# TYPE process_start_time_seconds gauge\n",
                "process_start_time_seconds 1700000005.5\n",
            )
        );
    }

    #[test]
    fn unavailable_process_sources_emit_no_zero_valued_series() {
        let mut text = String::new();
        append_snapshot(&mut text, ProcessMetrics::default());
        assert!(text.is_empty());

        append_snapshot(
            &mut text,
            ProcessMetrics {
                open_fds: Some(0),
                ..ProcessMetrics::default()
            },
        );
        assert_eq!(
            text,
            concat!(
                "# HELP process_open_fds Number of open file descriptors, excluding the scrape's directory reader.\n",
                "# TYPE process_open_fds gauge\n",
                "process_open_fds 0\n",
            )
        );
    }
}
