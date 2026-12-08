/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! A multi-process instance as real processes on one host: a source, rank 0 and the agents of
//! the peer ranks are separate OS processes (the `rank_node` example), the manager runs in
//! this one. Ranks are killed in the middle of a restore.
//!
//! Run from `selene-manager/` with `cargo test --features test-support`.

use std::{
    ffi::OsStr,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{Receiver, channel},
    thread,
    time::{Duration, Instant},
};

use selene_manager::testing::{Manager, free_address};

fn start_manager() -> Manager {
    let mut manager = Manager::new();
    manager.config.memory = 16 << 20;
    manager.config.staging = 16 << 20;
    manager.config.metrics = Some(free_address());
    manager.run();
    manager
}

struct Node {
    child: Child,
    input: ChildStdin,
    lines: Receiver<String>,
    name: String,
}

fn profile_dir(exe: &Path) -> Option<&Path> {
    let dir = exe.parent()?;
    if dir.file_name() == Some(OsStr::new("deps")) {
        return dir.parent();
    }
    if dir.file_name() == Some(OsStr::new("out")) {
        if let Some(build_dir) = dir
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .filter(|candidate| candidate.file_name() == Some(OsStr::new("build")))
        {
            return build_dir.parent();
        }
    }
    Some(dir)
}

fn example_path_from(
    exe: &Path,
    name: &str,
    exe_suffix: &str,
    target_dir: Option<&Path>,
) -> PathBuf {
    let file_name = format!("{name}{exe_suffix}");
    let profile = profile_dir(exe);
    let primary = profile
        .unwrap_or_else(|| exe.parent().unwrap_or(exe))
        .join("examples")
        .join(&file_name);
    if primary.is_file() {
        return primary;
    }
    if let (Some(target_dir), Some(profile)) = (target_dir, profile) {
        if let Some(profile_name) = profile.file_name() {
            if let Some(triple) = profile.parent().and_then(Path::file_name) {
                let cross = target_dir
                    .join(triple)
                    .join(profile_name)
                    .join("examples")
                    .join(&file_name);
                if cross.is_file() {
                    return cross;
                }
            }
            let host = target_dir
                .join(profile_name)
                .join("examples")
                .join(&file_name);
            if host.is_file() {
                return host;
            }
        }
    }
    primary
}

fn example(name: &str) -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    example_path_from(
        &exe,
        name,
        std::env::consts::EXE_SUFFIX,
        target_dir.as_deref(),
    )
}

impl Node {
    fn spawn(name: &str, args: &[&str]) -> Self {
        let path = example("rank_node");
        let mut child = Command::new(&path)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap_or_else(|error| {
                panic!(
                    "spawn {} (build `selene` tests into the same target directory first): {error}",
                    path.display()
                )
            });
        let input = child.stdin.take().unwrap();
        let output = child.stdout.take().unwrap();
        let (tx, lines) = channel();
        thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(|l| l.ok()) {
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        Self {
            child,
            input,
            lines,
            name: name.into(),
        }
    }

    fn send(&mut self, line: &str) {
        let _ = writeln!(self.input, "{line}");
        let _ = self.input.flush();
    }

    /// The next line that starts with `prefix`, within `seconds`.
    fn expect(&mut self, prefix: &str, seconds: u64) -> String {
        let deadline = Instant::now() + Duration::from_secs(seconds);
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) if line.starts_with(prefix) => return line,
                Ok(_) => {}
                Err(_) => panic!("{} said no `{prefix}` in {seconds}s", self.name),
            }
        }
    }

    /// Whether a line starting with `prefix` arrives within `seconds`.
    fn says(&mut self, prefix: &str, seconds: u64) -> bool {
        let deadline = Instant::now() + Duration::from_secs(seconds);
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) if line.starts_with(prefix) => return true,
                Ok(_) => {}
                Err(_) => return false,
            }
        }
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        self.kill();
    }
}

/// A cluster: the source, rank 0 and `world - 1` agents, all running.
struct Cluster {
    manager: Manager,
    source: Node,
    rank0: Node,
    agents: Vec<Node>,
}

fn cluster(world: usize, holds: &[bool]) -> Cluster {
    let manager = start_manager();
    let socket = manager.config.socket.to_str().unwrap().to_string();
    let world_text = world.to_string();
    let mut source = Node::spawn(
        "source",
        &["source", "--socket", &socket, "--world", &world_text],
    );
    let mut rank0 = Node::spawn(
        "rank 0",
        &["rank0", "--socket", &socket, "--world", &world_text],
    );
    let port = rank0.expect("link-port ", 15)["link-port ".len()..].to_string();
    let link = format!("127.0.0.1:{port}");
    let mut agents = Vec::new();
    for rank in 1..world {
        let hold = holds.get(rank - 1).copied().unwrap_or(false).to_string();
        agents.push(Node::spawn(
            &format!("agent {rank}"),
            &[
                "agent",
                "--socket",
                &socket,
                "--world",
                &world_text,
                "--rank",
                &rank.to_string(),
                "--link",
                &link,
                "--hold-copy",
                &hold,
            ],
        ));
    }
    source.expect("ready", 20);
    rank0.expect("ready", 20);
    for agent in &mut agents {
        agent.expect("ready", 20);
    }
    Cluster {
        manager,
        source,
        rank0,
        agents,
    }
}

fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_killed_peer_stops_rank_zero_and_quarantined_windows_wait_for_process_exit() {
    // Kill after submission while the peer holds its completion.
    let mut cluster = cluster(2, &[true]);
    cluster.rank0.send("restore");
    cluster.agents[0].expect("copy pending", 20);
    cluster.agents[0].kill();
    assert!(
        cluster.rank0.says("poll err", 30),
        "rank 0 did not stop when a rank died with a copy outstanding"
    );
    // No result was ever given for pages the dead rank may have been writing.
    assert!(!cluster.rank0.says("fetched ok", 1));
    // Rank zero cannot prove its peer drained and has quarantined the whole claim.
    wait_for("the claim to be quarantined", || {
        cluster.manager.gauge("pool_quarantined_bytes") > 0
    });
    cluster.rank0.kill();
    wait_for("all quarantined participants to exit", || {
        cluster.manager.gauge("pool_quarantined_bytes") == 0
    });
    cluster.source.send("quit");
}

#[test]
fn an_unfenced_peer_rank_holds_the_regions_across_a_clean_stop() {
    let mut cluster = cluster(2, &[true]);
    cluster.rank0.send("restore");
    cluster.agents[0].expect("copy pending", 20);
    cluster.rank0.kill();
    cluster.source.kill();
    cluster.manager.wait(|m| m.gauge("pool_sessions") == 0);

    cluster.manager.restart();
    cluster.manager.wait(|m| m.gauge("pool_ready") == 1);
    assert_eq!(cluster.manager.gauge("pool_regions_held"), 1);
    cluster.agents[0].kill();
    cluster.manager.wait(|m| m.gauge("pool_regions_held") == 0);
}

#[test]
fn a_killed_rank_zero_lets_the_agents_drain_attest_and_exit() {
    let mut cluster = cluster(2, &[true]);
    cluster.rank0.send("restore");
    cluster.agents[0].expect("copy pending", 20);
    cluster.rank0.kill();
    cluster.agents[0].send("release");
    // The agent sees its link close, finishes the copy it started, attests to the manager and
    // stops.
    assert!(
        cluster.agents[0].says("agent disabled", 30),
        "the agent did not stop when rank 0 died"
    );
    cluster.agents[0].expect("closed ", 30);
    wait_for("the windows to be returned", || {
        cluster.manager.gauge("pool_quarantined_bytes") == 0
    });
    cluster.source.send("quit");
}

#[test]
fn example_path_resolves_legacy_and_build_dir_layouts() {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let root = loop {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let candidate = std::env::temp_dir().join(format!(
            "selene-rank-processes-layout-{}-{id}",
            std::process::id()
        ));
        match fs::create_dir(&candidate) {
            Ok(()) => break TempDir(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => panic!("create temp dir {}: {error}", candidate.display()),
        }
    };

    let touch = |path: &Path| {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"").unwrap();
    };

    // 1. Legacy Cargo layout: <target>/<profile>/deps/<test-bin>
    let legacy_target = root.0.join("legacy-target");
    let legacy_example = legacy_target.join("release/examples/rank_node");
    touch(&legacy_example);
    let legacy_exe = legacy_target.join("release/deps/rank_processes-1234");
    assert_eq!(
        example_path_from(&legacy_exe, "rank_node", "", None),
        legacy_example
    );

    // 2. Legacy Cargo layout with explicit --target <triple>
    let legacy_cross_example =
        legacy_target.join("x86_64-unknown-linux-gnu/debug/examples/rank_node");
    touch(&legacy_cross_example);
    let legacy_cross_exe =
        legacy_target.join("x86_64-unknown-linux-gnu/debug/deps/rank_processes-1234");
    assert_eq!(
        example_path_from(&legacy_cross_exe, "rank_node", "", None),
        legacy_cross_example
    );

    // 3. Cargo 1.100+ build-dir layout: <target>/<profile>/build/<pkg>/<hash>/out/<test-bin>
    let new_target = root.0.join("cargo1100-target");
    let new_example = new_target.join("release/examples/rank_node");
    touch(&new_example);
    let new_exe = new_target.join(
        "release/build/flare-selene-manager/80748cd9103205fe/out/rank_processes-80748cd9103205fe",
    );
    assert_eq!(
        example_path_from(&new_exe, "rank_node", "", None),
        new_example
    );

    // 4. Cargo 1.100+ build-dir layout with --target <triple> and .exe suffix
    let win_example = new_target.join("x86_64-pc-windows-msvc/release/examples/rank_node.exe");
    touch(&win_example);
    let win_exe = new_target.join(
        "x86_64-pc-windows-msvc/release/build/flare-selene-manager/abcd/out/rank_processes-abcd.exe",
    );
    assert_eq!(
        example_path_from(&win_exe, "rank_node", ".exe", None),
        win_example
    );

    // 5. Split build-dir + CARGO_TARGET_DIR fallback (host and --target <triple>)
    let split_build = root.0.join("split-build");
    let split_target = root.0.join("split-target");
    let split_host_example = split_target.join("release/examples/rank_node");
    let split_cross_example =
        split_target.join("aarch64-unknown-linux-gnu/release/examples/rank_node");
    touch(&split_host_example);
    touch(&split_cross_example);
    let split_host_exe =
        split_build.join("release/build/flare-selene-manager/1111/out/rank_processes-1111");
    assert_eq!(
        example_path_from(&split_host_exe, "rank_node", "", Some(&split_target)),
        split_host_example
    );
    let split_cross_exe = split_build.join(
        "aarch64-unknown-linux-gnu/release/build/flare-selene-manager/2222/out/rank_processes-2222",
    );
    assert_eq!(
        example_path_from(&split_cross_exe, "rank_node", "", Some(&split_target)),
        split_cross_example
    );

    // 5b. Primary profile directory takes precedence over CARGO_TARGET_DIR when both exist
    assert_eq!(
        example_path_from(&new_exe, "rank_node", "", Some(&split_target)),
        new_example
    );

    // 6. Missing example returns expected profile path and does not escape to an unrelated parent
    let outer_decoy = root.0.join("examples/rank_node");
    touch(&outer_decoy);
    let missing_exe = root
        .0
        .join("missing-target/release/build/flare-selene-manager/9999/out/rank_processes-9999");
    assert_eq!(
        example_path_from(&missing_exe, "rank_node", "", None),
        root.0.join("missing-target/release/examples/rank_node")
    );
}
