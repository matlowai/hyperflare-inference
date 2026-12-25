/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Names the source of this build: the fork and the commit that was checked out (changes that were not
//! committed do not show). A build without the Git folder, e.g. from an archive, says "unknown" unless
//! FLARE_BUILD_COMMIT (and FLARE_BUILD_COMMIT_TIME, UTC) are set.

use std::{path::Path, process::Command};

const FORK: &str = "matlowai/hyperflare-inference";

fn git(arguments: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(arguments)
        .env("TZ", "UTC")
        .output()
        .ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    output.status.success().then(|| text.trim().to_owned())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // The archive may lie inside a folder with a Git history of its own, which says nothing about it.
    let own = git(&["rev-parse", "--show-prefix"]).as_deref() == Some("flare-cli/");
    if own {
        for name in ["HEAD", "logs/HEAD"] {
            if let Some(path) = git(&["rev-parse", "--git-path", name])
                && Path::new(&path).exists()
            {
                println!("cargo:rerun-if-changed={path}");
            }
        }
    }
    let value = |variable: &str, format: &str| {
        println!("cargo:rerun-if-env-changed={variable}");
        std::env::var(variable)
            .ok()
            .or_else(|| {
                let date = "--date=format-local:%Y-%m-%dT%H:%M:%SZ";
                own.then(|| git(&["show", "-s", "--abbrev=12", date, format, "HEAD"]))?
            })
            .map(|text| text.chars().filter(|c| c.is_ascii_graphic()).collect::<String>())
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| "unknown".to_owned())
    };
    let commit = value("FLARE_BUILD_COMMIT", "--format=%h");
    let time = value("FLARE_BUILD_COMMIT_TIME", "--format=%cd");
    println!("cargo:rustc-env=FLARE_FORK={FORK}");
    println!("cargo:rustc-env=FLARE_BUILD_COMMIT={commit}");
    println!("cargo:rustc-env=FLARE_BUILD_COMMIT_TIME={time}");
    // A release is stamped with its number, and its packaging expects `flare X.Y.Z` and no more.
    let version = std::env::var("CARGO_PKG_VERSION").unwrap();
    let text = match version.as_str() {
        "0.0.0" => format!("{version} ({FORK}, commit {commit}, {time})"),
        _ => version,
    };
    println!("cargo:rustc-env=FLARE_VERSION_TEXT={text}");
}
