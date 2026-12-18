/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The pool actor: sessions, readiness and the clock.

use flare_selene::shared::Limits;

use super::{
    Violation,
    claims::{Claim, ClaimKey, Participant, Party},
    index::{InstanceId, ScopeIndex, SourceId},
    ranks::{Agent, Ranks},
    store_bridge::{Link, PutKey, PutPhase, PutRec, StoreHandle},
    validate_scope,
};
use crate::{
    arena::Arena,
    data::channel::{self, Hub},
    local::{pidfd_exited, watch_pid},
    proto::v2::{self, server_message::M},
    record::Descriptor,
};
use std::{
    collections::{HashMap, HashSet},
    os::fd::OwnedFd,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot};

/// What a data-channel transfer belongs to.
#[derive(Clone, Copy, Debug)]
pub(super) enum ChanOwner {
    /// A peer rank's leg of a claim; the index is into the claim's `legs`.
    ClaimRank(ClaimKey, usize),
    Claim(ClaimKey),
    /// The source leg of a claim relayed through the manager.
    Source(ClaimKey),
    Put(PutKey),
    /// A peer rank's leg of a put; the index is into the put's `legs`.
    PutRank(PutKey, usize),
}

pub type Nonce = [u8; 16];
pub type ProcKey = (InstanceId, Nonce);
pub type ScopeId = [u8; 32];

/// The context an export is sized against when the staging region is checked: Flare's
/// usual per-request limit. The manager does not know a model's real maximum.
const REFERENCE_CONTEXT_TOKENS: u64 = 262_144;

/// Tokens of context one export can hold in `staging` bytes: whole pages and the row.
fn export_tokens(staging: u64, page_bytes: u64, row_bytes: u64, page_tokens: u64) -> u64 {
    staging.saturating_sub(row_bytes) / page_bytes.max(1) * page_tokens
}

/// The smallest `--staging` that can serve a restore of records that are not in the arena.
/// Such a restore reads the endpoint's row as one window, a row is never split, and the
/// staging allocator hands out power-of-two blocks. A page is also one window at least.
fn restore_staging_bytes(page_bytes: u64, row_bytes: u64) -> u64 {
    page_bytes
        .max(row_bytes)
        .max(4096)
        .checked_next_power_of_two()
        .unwrap_or(u64::MAX)
}

/// What to tell the operator when `staging` bytes of staging cannot serve a scope with
/// this geometry well.
fn staging_warnings(staging: u64, geometry: &Descriptor) -> Vec<String> {
    let mut warnings = Vec::new();
    let tokens = export_tokens(
        staging,
        geometry.page_bytes(),
        geometry.row_bytes(),
        geometry.page_tokens,
    );
    if tokens < REFERENCE_CONTEXT_TOKENS {
        warnings.push(format!(
            "--staging {staging} holds one export of about {tokens} tokens for the \
             scope that just opened (a page is {} bytes, the row {}); longer contexts are \
             refused as NO_WINDOWS and recomputed. Use at least {} for {REFERENCE_CONTEXT_TOKENS} tokens.",
            geometry.page_bytes(),
            geometry.row_bytes(),
            REFERENCE_CONTEXT_TOKENS.div_ceil(geometry.page_tokens.max(1)) * geometry.page_bytes()
                + geometry.row_bytes(),
        ));
    }
    let window = restore_staging_bytes(geometry.page_bytes(), geometry.row_bytes());
    if staging < window {
        warnings.push(format!(
            "--staging {staging} cannot hold the endpoint row of the scope that just opened \
             (the row is {} bytes and is read as one window of {window} bytes of staging), so a \
             restore of a record that is not in the arena is refused as BUDGET and recomputed. \
             Use at least {window}.",
            geometry.row_bytes(),
        ));
    }
    warnings
}

#[cfg(test)]
mod staging_tests {
    use super::*;

    #[test]
    fn staging_holds_whole_pages_and_the_row() {
        // 4 GiB, 2 MiB pages of 64 tokens, a 112 MiB row.
        assert_eq!(
            export_tokens(4 << 30, 2 << 20, 112 << 20, 64),
            ((4 << 30) - (112 << 20)) / (2 << 20) * 64
        );
        assert_eq!(export_tokens(1 << 20, 2 << 20, 0, 64), 0);
        assert_eq!(export_tokens(10, 0, 0, 64), 10 * 64);
    }

    fn geometry(page_bytes: u64, row_bytes: u64) -> Descriptor {
        Descriptor {
            identity: [1; 32],
            fingerprint: [2; 16],
            page_tokens: 64,
            ranks: vec![flare_selene::shared::record::RankSizes {
                planes: vec![page_bytes],
                row_bytes,
            }],
            pool_name: String::new(),
        }
    }

    fn budget_warnings(staging: u64, geometry: &Descriptor) -> Vec<String> {
        staging_warnings(staging, geometry)
            .into_iter()
            .filter(|warning| warning.contains("BUDGET"))
            .collect()
    }

    #[test]
    fn staging_that_cannot_hold_the_row_window_warns_of_refused_restores() {
        // A 160 MiB row is one window, which the allocator serves from a 256 MiB block.
        let value = geometry(1 << 20, 160 << 20);
        assert_eq!(restore_staging_bytes(1 << 20, 160 << 20), 256 << 20);
        let warnings = budget_warnings(192 << 20, &value);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("--staging 201326592 "), "{warnings:?}");
        assert!(
            warnings[0].contains("Use at least 268435456."),
            "{warnings:?}"
        );
        // A region of exactly the block, or a larger one, serves the restore.
        assert!(budget_warnings(256 << 20, &value).is_empty());
        assert!(budget_warnings(4 << 30, &value).is_empty());
    }

    #[test]
    fn a_small_row_needs_no_restore_warning() {
        let value = geometry(4000, 1000);
        assert_eq!(restore_staging_bytes(4096, 4096), 4096);
        assert!(budget_warnings(8 << 20, &value).is_empty());
    }
}

pub struct PoolConfig {
    pub name: String,
    pub limits: Limits,
    pub encryption: v2::Encryption,
    pub transports: Vec<v2::DataTransport>,
    /// The data channel instances without shared memory copy through, when the
    /// manager listens for other hosts.
    pub channel: Option<Hub>,
    /// The manager's shared regions, for the window assembly pass of multi-process instances.
    pub regions: Option<Arc<crate::regions::LocalRegions>>,
    /// True while the shared regions are held for the previous run's processes; claims are then
    /// refused `REGIONS_HELD`.
    pub held: Arc<std::sync::atomic::AtomicBool>,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            name: "default".into(),
            limits: Limits::default(),
            encryption: v2::Encryption::Plaintext,
            transports: vec![v2::DataTransport::Tcp],
            channel: None,
            regions: None,
            held: Arc::default(),
        }
    }
}

/// What `Hello` reads without asking the actor.
pub struct Shared {
    pub name: String,
    pub incarnation: u64,
    pub limits: Limits,
    pub readiness: Mutex<v2::ReadinessInfo>,
    /// Prometheus text for the pool's own state, refreshed on the manager's clock.
    pub metrics: Mutex<String>,
    pub shm: v2::SharedMemory,
    pub encryption: v2::Encryption,
    pub transports: Vec<v2::DataTransport>,
    pub uid: u32,
    pub gid: u32,
}

/// What the connection said about its peer.
#[derive(Clone, Debug)]
pub struct OpenPeer {
    /// A Unix-domain connection (the only kind whose credentials are meaningful).
    pub unix: bool,
    pub pid: u32,
    pub uid: u32,
    pub gid: u32,
    pub pidfd: Option<Arc<OwnedFd>>,
}

impl OpenPeer {
    pub(super) fn shared_memory(&self, uid: u32, gid: u32) -> bool {
        self.unix && self.uid == uid && self.gid == gid && (self.pid != 0 || self.pidfd.is_some())
    }
}

pub enum Event {
    Open {
        peer: OpenPeer,
        open: Box<v2::OpenSession>,
        tx: mpsc::Sender<v2::ServerMessage>,
        reply: oneshot::Sender<Option<u64>>,
    },
    Message {
        sid: u64,
        message: Box<v2::ClientMessage>,
    },
    Closed {
        sid: u64,
    },
    /// A peer rank's agent attaches.
    RankOpen {
        peer: OpenPeer,
        attach: Box<v2::RankAttach>,
        tx: mpsc::Sender<v2::RankServerMessage>,
        reply: oneshot::Sender<Option<u64>>,
    },
    RankMessage {
        aid: u64,
        message: Box<v2::RankClientMessage>,
    },
    RankClosed {
        aid: u64,
    },
    PutAnswer {
        process: ProcKey,
        put_id: u64,
        answer: std::io::Result<crate::store::PutAnswer>,
    },
    GetAnswer {
        key: super::claims::ClaimKey,
        answer: std::io::Result<crate::store::GetAnswer>,
    },
    Catalog {
        scope: ScopeId,
        event: crate::proto::CatalogEvent,
    },
    /// A data-channel handler reported.
    Channel(channel::Event),
    /// A window assembly pass of a put finished.
    PutPass {
        key: super::store_bridge::PutKey,
        index: u32,
        result: Result<super::pass::PassOut, super::pass::PassError>,
    },
    /// A window assembly pass finished.
    Pass {
        key: super::claims::ClaimKey,
        index: u32,
        result: Result<super::pass::PassOut, super::pass::PassError>,
    },
    Shutdown {
        done: oneshot::Sender<()>,
    },
}

#[derive(Clone)]
pub struct PoolHandle {
    pub events: mpsc::Sender<Event>,
    pub shared: Arc<Shared>,
}

/// Negotiated packed-envelope capabilities for a lookup or claim transfer.
/// When `source_sid` names a peer instance session, both requester and source must have
/// negotiated packed envelope support (so raw-only peer sources remain isolated).
pub(super) fn packed_caps(
    sessions: &HashMap<u64, Session>,
    requester_sid: u64,
    source_sid: Option<u64>,
) -> Option<&v2::CodecCaps> {
    if let Some(src_sid) = source_sid
        && sessions.get(&src_sid).and_then(|s| s.codec.as_ref()).is_none()
    {
        return None;
    }
    sessions
        .get(&requester_sid)
        .and_then(|s| s.codec.as_ref())
}

pub(super) struct Session {
    pub(super) codec: Option<v2::CodecCaps>,
    pub(super) offered_codec: Option<v2::CodecCaps>,
    pub sid: u64,
    pub instance: InstanceId,
    pub nonce: Nonce,
    pub scope: ScopeId,
    pub tx: mpsc::Sender<v2::ServerMessage>,
    pub shm: bool,
    pub pid: u32,
    pub export_slots: u32,
    pub claim_slots: u32,
    pub need_resync: bool,
    pub syncing: bool,
    pub lookups: HashSet<u64>,
    /// `Goodbye` with this value was received.
    pub goodbye: Option<bool>,
    /// The outbound queue overflowed; the session is closed at the next turn.
    pub overflowed: bool,
    /// Set for rank 0 of a multi-process instance.
    pub ranks: Option<Ranks>,
}

pub(super) struct Instance {
    pub current: Option<u64>,
    pub scope: ScopeId,
}

pub(super) struct Proc {
    pub pid: Option<u32>,
    pub pidfd: Option<Arc<OwnedFd>>,
    /// Kernel boot-tick start time for a visible PID, used when no peer pidfd is available.
    pub start_time: Option<u64>,
    pub exited: bool,
    pub claim_hw: u64,
    pub put_hw: u64,
    /// When the process last had no session; a process nobody can watch is forgotten after
    /// an hour of that.
    pub idle_since: Option<Instant>,
    /// The process's connection to the manager's store, opened on first use.
    pub link: Option<Link>,
}

const PID_FS_MAGIC: i64 = 0x5049_4446;

/// Compares two pidfds using Linux 6.9+ `pidfs` `(st_dev, st_ino)` identity.
/// Returns `Some(true)` if both descriptors refer to the same OS process, `Some(false)`
/// if they refer to different processes, or `None` on pre-6.9 kernels (`anon_inodefs`)
/// where pidfds share a single synthetic inode and equality cannot be proved.
pub(super) fn pidfd_same_process(a: &Arc<OwnedFd>, b: &Arc<OwnedFd>) -> Option<bool> {
    use std::os::fd::AsRawFd;
    if Arc::ptr_eq(a, b) {
        return Some(true);
    }
    let mut sfs_a: libc::statfs = unsafe { std::mem::zeroed() };
    let mut sfs_b: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstatfs(a.as_raw_fd(), &mut sfs_a) } != 0
        || unsafe { libc::fstatfs(b.as_raw_fd(), &mut sfs_b) } != 0
    {
        return None;
    }
    if sfs_a.f_type as i64 != PID_FS_MAGIC || sfs_b.f_type as i64 != PID_FS_MAGIC {
        return None;
    }
    let mut st_a: libc::stat = unsafe { std::mem::zeroed() };
    let mut st_b: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(a.as_raw_fd(), &mut st_a) } != 0
        || unsafe { libc::fstat(b.as_raw_fd(), &mut st_b) } != 0
    {
        return None;
    }
    Some((st_a.st_dev, st_a.st_ino) == (st_b.st_dev, st_b.st_ino))
}

/// Verified exit-watch state staged for a shared-memory peer before mutating `procs`.
pub(super) struct StagedWatch {
    pid: Option<u32>,
    pidfd: Option<Arc<OwnedFd>>,
    start_time: Option<u64>,
}

impl StagedWatch {
    /// Captures a live watch for `peer`. Returns `None` if its identity cannot be established.
    pub(super) fn prepare(peer: &OpenPeer) -> Option<Self> {
        let started_pid = peer.unix.then_some(peer.pid).filter(|pid| *pid != 0);
        if let Some(pid) = started_pid {
            let pidfd = match peer.pidfd.as_ref() {
                Some(fd) => Some(Arc::clone(fd)),
                None => {
                    let (fd, exited) = watch_pid(pid);
                    if exited {
                        return None;
                    }
                    fd.map(Arc::new)
                }
            };
            let start_time = crate::local::process_start(pid)?;
            if pidfd.as_ref().is_some_and(|fd| pidfd_exited(fd)) {
                return None;
            }
            Some(Self {
                pid: Some(pid),
                pidfd,
                start_time: Some(start_time),
            })
        } else if let Some(fd) = peer.pidfd.as_ref() {
            if pidfd_exited(fd) {
                return None;
            }
            Some(Self {
                pid: None,
                pidfd: Some(Arc::clone(fd)),
                start_time: None,
            })
        } else {
            None
        }
    }
}

pub(super) enum ShmAdmissionError {
    /// Another OS process (or an already-exited watch, or an incompatible namespace link)
    /// already owns this `(instance, nonce)` key. Clients must not retry infinitely.
    IdentityConflict,
    /// The peer exited before admission completed or the store failed to persist the holder.
    Unavailable,
}

pub(super) struct StagedShmAdmission {
    pub(super) watch: Option<StagedWatch>,
    pub(super) link: Option<Link>,
}

impl Proc {
    pub(super) fn is_watched(&self) -> bool {
        self.pid.is_some() || self.pidfd.is_some()
    }

    pub(super) fn all_watched_exited(&self) -> bool {
        self.all_watched_exited_with(true, crate::local::process_start, crate::local::pid_exited)
    }

    pub(super) fn all_watched_exited_with(
        &self,
        check_start_time: bool,
        read_start: impl FnOnce(u32) -> Option<u64>,
        check_pid_exited: impl FnOnce(u32) -> bool,
    ) -> bool {
        if let Some(fd) = &self.pidfd {
            pidfd_exited(fd)
        } else if let Some(pid) = self.pid {
            let Some(recorded) = self.start_time else {
                return false;
            };
            if check_start_time {
                match read_start(pid) {
                    Some(observed) => observed != recorded,
                    None => check_pid_exited(pid),
                }
            } else {
                check_pid_exited(pid)
            }
        } else {
            false
        }
    }

    /// Verifies that an attaching peer is the OS process already holding this process key.
    fn verify_peer_identity(
        &self,
        peer: &OpenPeer,
        compare_pidfd: impl Fn(&Arc<OwnedFd>, &Arc<OwnedFd>) -> Option<bool>,
    ) -> Result<(), ShmAdmissionError> {
        if self.exited {
            return Err(ShmAdmissionError::IdentityConflict);
        }
        if (self.pidfd.is_some() && self.all_watched_exited())
            || peer.pidfd.as_ref().is_some_and(|fd| pidfd_exited(fd))
        {
            return Err(ShmAdmissionError::Unavailable);
        }
        if let (Some(existing_fd), Some(incoming_fd)) =
            (self.pidfd.as_ref(), peer.pidfd.as_ref())
        {
            match compare_pidfd(existing_fd, incoming_fd) {
                Some(true) => return Ok(()),
                Some(false) => return Err(ShmAdmissionError::IdentityConflict),
                None => {}
            }
        }
        let Some(existing_pid) = self.pid else {
            return Err(ShmAdmissionError::IdentityConflict);
        };
        if !peer.unix || peer.pid != existing_pid {
            return Err(ShmAdmissionError::IdentityConflict);
        }
        let observed = crate::local::process_start(existing_pid)
            .ok_or(ShmAdmissionError::Unavailable)?;
        if self.start_time != Some(observed) {
            return Err(ShmAdmissionError::IdentityConflict);
        }
        Ok(())
    }

    pub(super) fn apply_watch(&mut self, watch: StagedWatch) {
        self.pid = watch.pid;
        self.pidfd = watch.pidfd;
        self.start_time = watch.start_time;
        self.exited = false;
    }
}

pub(super) struct ScopeState {
    pub valid: super::ValidScope,
    pub index: ScopeIndex,
}

pub struct Core {
    pub(super) cfg: PoolConfig,
    pub(super) store: Option<StoreHandle>,
    pub(super) self_tx: mpsc::Sender<Event>,
    pub(super) puts: HashMap<PutKey, PutRec>,
    pub(super) present_puts: u64,
    pub(super) unlinked_puts: u64,
    /// Open data-channel transfers by id.
    pub(super) channels: HashMap<u64, ChanOwner>,
    pub(super) catalogs: HashSet<ScopeId>,
    pub(super) shared: Arc<Shared>,
    pub(super) incarnation: u64,
    pub(super) staging: Arena,
    pub(super) sessions: HashMap<u64, Session>,
    pub(super) next_session: u64,
    pub(super) instances: HashMap<InstanceId, Instance>,
    pub(super) procs: HashMap<ProcKey, Proc>,
    pub(super) last_proc_start_poll: Option<Instant>,
    #[cfg(test)]
    pub(super) force_pre_pidfs: bool,
    /// Attached peer ranks of multi-process instances, by attachment id.
    pub(super) agents: HashMap<u64, Agent>,
    /// A session of this process is being replaced by another of the same process.
    pub(super) reconnecting: Option<ProcKey>,
    pub(super) scopes: HashMap<ScopeId, ScopeState>,
    pub(super) claims: HashMap<super::claims::ClaimKey, Claim>,
    pub(super) exports: HashMap<u64, super::claims::ClaimKey>,
    pub(super) next_export: u64,
    /// Counters by metric name and label, for the metrics text.
    pub(super) counters: std::collections::BTreeMap<(&'static str, String), u64>,
    pub(super) lookup_queue: super::lookup::LookupQueue,
    pub(super) state: v2::ReadinessState,
    pub(super) shutting_down: Option<oneshot::Sender<()>>,
    pub(super) euid: u32,
    pub(super) egid: u32,
    #[cfg(test)]
    pub(super) quarantine_logs: Vec<String>,
}

pub fn random_incarnation() -> u64 {
    use std::io::Read;
    let mut bytes = [0u8; 8];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .expect("read /dev/urandom");
    u64::from_le_bytes(bytes) | 1
}

impl Core {
    /// Builds the actor and its handle. `shm` describes the region files the
    /// store opened; `staging` is a handle on the staging region the claims
    /// carve windows from.
    pub fn new(
        cfg: PoolConfig,
        shm: v2::SharedMemory,
        staging: Arena,
        store: Option<mpsc::Sender<crate::store::StoreCommand>>,
    ) -> (Self, PoolHandle, mpsc::Receiver<Event>) {
        let incarnation = random_incarnation();
        let euid = unsafe { libc::geteuid() };
        let egid = unsafe { libc::getegid() };
        let shared = Arc::new(Shared {
            name: cfg.name.clone(),
            incarnation,
            limits: cfg.limits.clone(),
            readiness: Mutex::new(v2::ReadinessInfo::default()),
            metrics: Mutex::new(String::new()),
            shm,
            encryption: cfg.encryption,
            transports: cfg.transports.clone(),
            uid: euid,
            gid: egid,
        });
        let (events, receiver) = mpsc::channel(4096);
        let mut core = Self {
            cfg,
            store: store.map(|commands| StoreHandle {
                commands,
                next_connection: 1 << 40,
                next_transfer: 0,
            }),
            self_tx: events.clone(),
            puts: HashMap::new(),
            present_puts: 0,
            unlinked_puts: 0,
            channels: HashMap::new(),
            catalogs: HashSet::new(),
            shared: shared.clone(),
            incarnation,
            staging,
            sessions: HashMap::new(),
            next_session: 0,
            instances: HashMap::new(),
            procs: HashMap::new(),
            last_proc_start_poll: None,
            #[cfg(test)]
            force_pre_pidfs: false,
            agents: HashMap::new(),
            reconnecting: None,
            scopes: HashMap::new(),
            claims: HashMap::new(),
            exports: HashMap::new(),
            next_export: 0,
            counters: Default::default(),
            lookup_queue: Default::default(),
            state: v2::ReadinessState::Ready,
            shutting_down: None,
            euid,
            egid,
            #[cfg(test)]
            quarantine_logs: Vec::new(),
        };
        core.update_readiness();
        (core, PoolHandle { events, shared }, receiver)
    }

    /// Says once per scope, when its geometry first arrives, whether the staging region
    /// can hold one export of a long context and the largest window a restore reads. A
    /// GPU export reserves staging for the whole export, so a longer context than this is
    /// refused and recomputed.
    fn check_staging(&self, scope: &super::ValidScope) {
        for warning in staging_warnings(self.staging.capacity() as u64, &scope.descriptor) {
            eprintln!("selene: warning: {warning}");
        }
    }

    /// Runs until `Shutdown` has drained the claims in flight.
    pub async fn run(mut self, mut events: mpsc::Receiver<Event>) {
        let mut tick = tokio::time::interval(Duration::from_millis(10));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                event = events.recv() => {
                    let Some(event) = event else { break };
                    self.handle(event);
                    // Answer lookups as soon as no more work is waiting, so a lone lookup
                    // does not wait for the clock; a burst still queues and meets the
                    // concurrency bound before the first of it is answered.
                    while events.is_empty() && !self.lookup_queue.is_empty() {
                        self.lookup_pass();
                    }
                }
                _ = tick.tick() => self.tick(),
            }
            if self.shutting_down.is_some() && self.drained() {
                break;
            }
        }
        self.finish_shutdown();
    }

    pub(super) fn handle(&mut self, event: Event) {
        match event {
            Event::Open {
                peer,
                open,
                tx,
                reply,
            } => {
                let sid = self.open(peer, *open, tx);
                let _ = reply.send(sid);
            }
            Event::Message { sid, message } => self.message(sid, *message),
            Event::Closed { sid } => self.session_lost(sid),
            Event::RankOpen {
                peer,
                attach,
                tx,
                reply,
            } => {
                let aid = self.rank_open(peer, *attach, tx);
                let _ = reply.send(aid);
            }
            Event::RankMessage { aid, message } => self.rank_message(aid, *message),
            Event::RankClosed { aid } => self.rank_closed(aid),
            Event::PutAnswer {
                process,
                put_id,
                answer,
            } => self.put_answer(process, put_id, answer),
            Event::GetAnswer { key, answer } => self.get_answer(key, answer),
            Event::Catalog { scope, event } => self.catalog_event(scope, event),
            Event::Channel(event) => self.channel_event(event),
            Event::Pass { key, index, result } => self.pass_done(key, index, result),
            Event::PutPass { key, index, result } => self.put_pass_done(key, index, result),
            Event::Shutdown { done } => self.begin_shutdown(done),
        }
        self.flush_overflowed();
    }

    // ------------------------------------------------------------------ sending

    pub(super) fn send(&mut self, sid: u64, m: M) {
        let incarnation = self.incarnation;
        let Some(session) = self.sessions.get_mut(&sid) else {
            return;
        };
        let message = v2::ServerMessage {
            header: Some(v2::Header {
                manager_incarnation: incarnation,
                session_incarnation: sid,
            }),
            m: Some(m),
        };
        match session.tx.try_send(message) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => session.overflowed = true,
            // The client has gone; its reader reports the end of the stream.
            Err(mpsc::error::TrySendError::Closed(_)) => {}
        }
    }

    /// A session that cannot keep up with its queue is closed rather than allowed to
    /// grow the manager.
    fn flush_overflowed(&mut self) {
        let stuck: Vec<u64> = self
            .sessions
            .values()
            .filter(|session| session.overflowed)
            .map(|session| session.sid)
            .collect();
        for sid in stuck {
            eprintln!("selene: closing session {sid}: its outbound queue is full");
            self.session_lost(sid);
        }
    }

    pub(super) fn close_session(&mut self, sid: u64, reason: v2::ClosingReason, detail: &str) {
        self.send(
            sid,
            M::Closing(v2::SessionClosing {
                reason: reason as i32,
                detail: detail.to_string(),
            }),
        );
        self.session_lost(sid);
    }

    pub(super) fn violation(&mut self, sid: u64, violation: Violation) {
        eprintln!(
            "selene: protocol violation on session {sid}: {}",
            violation.0
        );
        self.close_session(
            sid,
            v2::ClosingReason::ClosingProtocolViolation,
            &violation.0,
        );
    }

    // ------------------------------------------------------------------ open

    /// Verifies that `peer` can safely own shared-memory access on `proc_key` and stages
    /// its exit watch and durable store holder BEFORE mutating pool state or superseding
    /// any live session/agent.
    pub(super) fn prepare_shm_admission(
        &mut self,
        proc_key: ProcKey,
        peer: &OpenPeer,
        descriptor: &crate::record::Descriptor,
    ) -> Result<StagedShmAdmission, ShmAdmissionError> {
        #[cfg(test)]
        if self.force_pre_pidfs {
            return self.prepare_shm_admission_with(proc_key, peer, descriptor, |_, _| None);
        }
        self.prepare_shm_admission_with(proc_key, peer, descriptor, pidfd_same_process)
    }

    pub(super) fn prepare_shm_admission_with(
        &mut self,
        proc_key: ProcKey,
        peer: &OpenPeer,
        descriptor: &crate::record::Descriptor,
        compare_pidfd: impl Fn(&Arc<OwnedFd>, &Arc<OwnedFd>) -> Option<bool>,
    ) -> Result<StagedShmAdmission, ShmAdmissionError> {
        let mut staged_watch = None;
        let existing_link = if let Some(existing) = self.procs.get(&proc_key) {
            if existing.is_watched() {
                existing.verify_peer_identity(peer, compare_pidfd)?;
            } else {
                staged_watch = Some(
                    StagedWatch::prepare(peer).ok_or(ShmAdmissionError::Unavailable)?,
                );
            }
            existing.link
        } else {
            staged_watch = Some(
                StagedWatch::prepare(peer).ok_or(ShmAdmissionError::Unavailable)?,
            );
            None
        };

        let mut staged_link = None;
        if self.store.is_some() {
            let expected_ns = descriptor.namespace_id();
            match existing_link {
                Some(link) if link.holder_recorded => {
                    if link.namespace != expected_ns {
                        return Err(ShmAdmissionError::IdentityConflict);
                    }
                }
                Some(mut link) => {
                    // Retained channel-only link: upgrade in place if the namespace matches,
                    // preserving any in-flight transfers on `link.connection`.
                    if link.namespace != expected_ns {
                        return Err(ShmAdmissionError::IdentityConflict);
                    }
                    if !self.register_store_holder(link.connection, peer.pid, Some(proc_key.1)) {
                        return Err(ShmAdmissionError::Unavailable);
                    }
                    link.holder_recorded = true;
                    staged_link = Some(link);
                }
                None => {
                    let Some(link) =
                        self.open_store_link(descriptor.clone(), peer.pid, Some(proc_key.1), true)
                    else {
                        return Err(ShmAdmissionError::Unavailable);
                    };
                    staged_link = Some(link);
                }
            }
        }
        Ok(StagedShmAdmission {
            watch: staged_watch,
            link: staged_link,
        })
    }

    /// A channel-only peer may share a live holder's process key only when it is the same process.
    pub(super) fn verify_unshared_admission(
        &self,
        proc_key: ProcKey,
        peer: &OpenPeer,
    ) -> Result<(), ShmAdmissionError> {
        let Some(existing) = self.procs.get(&proc_key).filter(|proc| proc.is_watched()) else {
            return Ok(());
        };
        #[cfg(test)]
        if self.force_pre_pidfs {
            return existing.verify_peer_identity(peer, |_, _| None);
        }
        existing.verify_peer_identity(peer, pidfd_same_process)
    }

    pub(super) fn open(
        &mut self,
        peer: OpenPeer,
        open: v2::OpenSession,
        tx: mpsc::Sender<v2::ServerMessage>,
    ) -> Option<u64> {
        let refuse = |status: v2::OpenStatus, core: &Core| {
            let _ = tx.try_send(v2::ServerMessage {
                header: Some(v2::Header {
                    manager_incarnation: core.incarnation,
                    session_incarnation: 0,
                }),
                m: Some(M::Opened(v2::SessionOpened {
                    status: status as i32,
                    ..Default::default()
                })),
            });
            None
        };
        if self.shutting_down.is_some() || self.state == v2::ReadinessState::Draining {
            return refuse(v2::OpenStatus::ShuttingDown, self);
        }
        let Ok(offered_codec) = flare_selene::shared::packed::canonical_caps(open.codec.as_ref())
        else {
            return refuse(v2::OpenStatus::InvalidScope, self);
        };
        if open.manager_incarnation != self.incarnation {
            return refuse(v2::OpenStatus::StaleManager, self);
        }
        let Some(scope) = validate_scope(open.scope.as_ref(), &self.cfg.name) else {
            return refuse(v2::OpenStatus::InvalidScope, self);
        };
        let (Ok(instance), Ok(nonce)) = (
            InstanceId::try_from(open.instance_id.as_slice()),
            Nonce::try_from(open.process_nonce.as_slice()),
        ) else {
            return refuse(v2::OpenStatus::InvalidScope, self);
        };
        let ranks = if open.rank_secret.is_empty() {
            None
        } else {
            match <[u8; 32]>::try_from(open.rank_secret.as_slice()) {
                Ok(secret) if scope.descriptor.ranks.len() >= 2 => Some(Ranks {
                    world: scope.descriptor.ranks.len() as u32,
                    secret,
                }),
                _ => return refuse(v2::OpenStatus::InvalidScope, self),
            }
        };
        let codec = offered_codec
            .as_ref()
            .filter(|caps| caps.envelope_revision == flare_selene::shared::packed::REVISION)
            .cloned();
        let limits = &self.cfg.limits;
        let shm = peer.shared_memory(self.euid, self.egid);
        // A session without shared memory serves exports over the data channel.
        let export_slots = if shm || self.cfg.channel.is_some() {
            open.export_slots.min(limits.max_export_slots)
        } else {
            0
        };
        let claim_slots = open.claim_slots.min(limits.max_claims_in_flight);

        // Complete all fallible admission checks (scope capacity and store holder registration
        // or prior-hold settlement) BEFORE superseding any incumbent session or installing a
        // fresh scope/catalog subscription so a refused open leaves live sessions and store
        // resources untouched.
        let old = self.instances.get(&instance).and_then(|i| i.current);
        let proc_key = (instance, nonce);
        const MAX_SCOPES: usize = 64;
        let fresh = !self.scopes.contains_key(&scope.id);
        if fresh && self.scopes.len() >= MAX_SCOPES {
            let active_scopes = self.active_scopes_excluding(old);
            let retained = self
                .scopes
                .iter()
                .filter(|(id, state)| active_scopes.contains(*id) || state.index.len() > 0)
                .count();
            if retained >= MAX_SCOPES {
                return refuse(v2::OpenStatus::InvalidScope, self);
            }
        }

        // Opening a shared-memory session is the process telling the manager it is back:
        // shared-memory holders register their store connection now (PROTOCOL.md 8.6).
        // Unlike `Core::rank_open`, `Core::open` always uses shared memory whenever
        // `peer.shared_memory(euid, egid)` is true, so `!shm` peers (TCP or mismatched
        // UID/GID Unix peers) could never have held this manager's shared memory and must
        // not settle prior shared-memory holds.
        let staged_shm = if shm {
            match self.prepare_shm_admission(proc_key, &peer, &scope.descriptor) {
                Ok(staged) => Some(staged),
                Err(ShmAdmissionError::IdentityConflict) => {
                    return refuse(v2::OpenStatus::InvalidScope, self);
                }
                Err(ShmAdmissionError::Unavailable) => {
                    return refuse(v2::OpenStatus::ShuttingDown, self);
                }
            }
        } else {
            match self.verify_unshared_admission(proc_key, &peer) {
                Ok(()) => {}
                Err(ShmAdmissionError::IdentityConflict) => {
                    return refuse(v2::OpenStatus::InvalidScope, self);
                }
                Err(ShmAdmissionError::Unavailable) => {
                    return refuse(v2::OpenStatus::ShuttingDown, self);
                }
            }
            if self
                .procs
                .get(&proc_key)
                .and_then(|proc| proc.link)
                .is_some_and(|link| link.namespace != scope.descriptor.namespace_id())
            {
                return refuse(v2::OpenStatus::InvalidScope, self);
            }
            None
        };

        if let Some(old) = old {
            // Retain live ranks only when capabilities, scope, and rank secret still match.
            let old_sess = &self.sessions[&old];
            let compatible = old_sess.offered_codec == offered_codec
                && old_sess.scope == scope.id
                && old_sess.ranks == ranks;
            self.reconnecting = compatible.then_some((instance, nonce));
            self.close_session(
                old,
                v2::ClosingReason::ClosingSuperseded,
                "a newer session opened",
            );
            self.reconnecting = None;
        }

        self.next_session += 1;
        let sid = self.next_session;
        let entry = self.procs.entry(proc_key).or_insert_with(|| Proc {
            pid: None,
            pidfd: None,
            start_time: None,
            exited: false,
            claim_hw: 0,
            put_hw: 0,
            idle_since: None,
            link: None,
        });
        entry.idle_since = None;
        if let Some(staged) = staged_shm {
            if let Some(watch) = staged.watch {
                entry.apply_watch(watch);
            }
            if let Some(link) = staged.link {
                entry.link = Some(link);
            }
        }
        debug_assert!(
            !shm
                || self.store.is_none()
                || self
                    .procs
                    .get(&proc_key)
                    .and_then(|p| p.link)
                    .is_some_and(|l| l.holder_recorded)
        );
        if fresh && self.scopes.len() >= MAX_SCOPES {
            let active_scopes = self.active_scopes_excluding(None);
            let evicted: Vec<ScopeId> = self
                .scopes
                .iter()
                .filter(|(id, state)| !active_scopes.contains(*id) && state.index.len() == 0)
                .map(|(id, _)| *id)
                .collect();
            for evicted_id in evicted {
                if let Some(state) = self.scopes.remove(&evicted_id)
                    && self.catalogs.remove(&evicted_id)
                {
                    let namespace = state.valid.descriptor.namespace_id();
                    let still_watched = self.catalogs.iter().any(|other| {
                        self.scopes
                            .get(other)
                            .is_some_and(|s| s.valid.descriptor.namespace_id() == namespace)
                    });
                    if !still_watched {
                        self.store_send(crate::store::StoreCommand::UnwatchCatalog { namespace });
                    }
                }
            }
            debug_assert!(self.scopes.len() < MAX_SCOPES);
        }
        self.scopes.entry(scope.id).or_insert_with(|| ScopeState {
            valid: scope.clone(),
            index: ScopeIndex::default(),
        });
        if fresh {
            self.watch_catalog(scope.id);
            self.check_staging(&scope);
        }
        self.instances.insert(
            instance,
            Instance {
                current: Some(sid),
                scope: scope.id,
            },
        );
        self.sessions.insert(
            sid,
            Session {
                offered_codec,
                codec: codec.clone(),
                sid,
                instance,
                nonce,
                scope: scope.id,
                tx,
                shm,
                pid: peer.pid,
                export_slots,
                claim_slots,
                need_resync: true,
                syncing: false,
                lookups: HashSet::new(),
                goodbye: None,
                overflowed: false,
                ranks,
            },
        );
        let readiness = self.readiness_info();
        let scope_id = scope.id.to_vec();
        self.send(
            sid,
            M::Opened(v2::SessionOpened {
                codec,
                status: v2::OpenStatus::OpenOk as i32,
                session_incarnation: sid,
                scope_id,
                export_slots,
                readiness: Some(readiness),
            }),
        );
        self.update_readiness();
        Some(sid)
    }

    // ------------------------------------------------------------------ lost

    fn active_scopes_excluding(&self, excluded_sid: Option<u64>) -> HashSet<[u8; 32]> {
        self.sessions
            .iter()
            .filter(|&(&id, _)| Some(id) != excluded_sid)
            .map(|(_, s)| s.scope)
            .chain(
                self.claims
                    .values()
                    .filter_map(|c| self.instances.get(&c.key.0).map(|i| i.scope)),
            )
            .chain(
                self.puts
                    .keys()
                    .filter_map(|k| self.instances.get(&k.0).map(|i| i.scope)),
            )
            .collect()
    }

    /// The session's stream ended or it was closed. Everything it owned is lost.
    pub(super) fn session_lost(&mut self, sid: u64) {
        let Some(session) = self.sessions.remove(&sid) else {
            return;
        };
        let proc_key = (session.instance, session.nonce);
        if !self
            .sessions
            .values()
            .any(|other| (other.instance, other.nonce) == proc_key)
        {
            if let Some(proc) = self.procs.get_mut(&proc_key) {
                proc.idle_since = Some(Instant::now());
            }
        }
        if session.goodbye == Some(true) {
            self.party_quiesced(proc_key);
        }
        let is_current = self
            .instances
            .get(&session.instance)
            .is_some_and(|instance| instance.current == Some(sid));
        if is_current {
            if let Some(instance) = self.instances.get_mut(&session.instance) {
                instance.current = None;
            }
            if let Some(scope) = self.scopes.get_mut(&session.scope) {
                scope.index.clear(SourceId::Instance(session.instance));
            }
        }
        self.session_claims_lost(sid, &session);
        self.puts_lost(&session);
        if session.ranks.is_some() && is_current && self.reconnecting != Some(proc_key) {
            self.rank0_lost(session.instance, session.nonce);
        }
        self.update_readiness();
    }

    // ------------------------------------------------------------------ messages

    fn message(&mut self, sid: u64, message: v2::ClientMessage) {
        let Some(header) = message.header else {
            return self.violation(sid, Violation::new("message without a header"));
        };
        if header.manager_incarnation != self.incarnation {
            // A message from before a manager restart: dropped.
            return;
        }
        let Some(body) = message.m else {
            return self.violation(sid, Violation::new("empty message"));
        };
        let fence_class = matches!(
            body,
            v2::client_message::M::FenceAck(_)
                | v2::client_message::M::ClaimRelease(_)
                | v2::client_message::M::WindowReleased(_)
                | v2::client_message::M::ExportEnd(_)
        );
        let current = self.sessions.get(&sid).is_some_and(|session| {
            self.instances
                .get(&session.instance)
                .is_some_and(|instance| instance.current == Some(sid))
        });
        if !self.sessions.contains_key(&sid) {
            return;
        }
        if !current && !fence_class {
            return self.close_session(
                sid,
                v2::ClosingReason::ClosingStaleSession,
                "superseded session",
            );
        }
        if header.session_incarnation != sid && !fence_class {
            return self.close_session(
                sid,
                v2::ClosingReason::ClosingStaleSession,
                "wrong session incarnation",
            );
        }
        use v2::client_message::M as C;
        let result = match body {
            C::Open(_) => Err(Violation::new("a second open on a session")),
            C::Goodbye(goodbye) => {
                if let Some(session) = self.sessions.get_mut(&sid) {
                    session.goodbye = Some(goodbye.quiesced);
                }
                Ok(())
            }
            C::ResyncBegin(m) => self.resync_begin(sid, m),
            C::ResyncChunk(m) => self.resync_chunk(sid, m),
            C::ResyncEnd(m) => self.resync_end(sid, m),
            C::Notices(m) => self.notices(sid, m),
            C::Lookup(m) => self.lookup(sid, m),
            C::LookupCancel(m) => {
                self.lookup_cancel(sid, m.lookup_id);
                Ok(())
            }
            C::Claim(m) => self.claim(sid, m),
            C::ClaimRelease(m) => self.claim_release(sid, m.claim_id),
            C::WindowReleased(m) => self.window_released(sid, m),
            C::CopyResult(m) => self.copy_result(sid, m),
            C::FenceAck(m) => self.fence_ack(sid, m),
            C::PinAck(m) => self.pin_ack(sid, m),
            C::WindowFilled(m) => self.window_filled(sid, m),
            C::ExportEnd(m) => self.export_end(sid, m),
            C::PutBegin(m) => self.put_begin(sid, m),
            C::PutFilled(m) => self.put_filled(sid, m),
            C::PutCommit(m) => self.put_commit(sid, m),
            C::PutCancel(m) => self.put_cancel(sid, m),
        };
        if let Err(violation) = result {
            self.violation(sid, violation);
        }
    }

    // ------------------------------------------------------------------ readiness

    pub(super) fn readiness_info(&self) -> v2::ReadinessInfo {
        v2::ReadinessInfo {
            state: self.state as i32,
        }
    }

    pub(super) fn ready(&self) -> bool {
        self.state == v2::ReadinessState::Ready
    }

    /// Recomputes the readiness state and pushes it when it changed.
    pub(super) fn update_readiness(&mut self) {
        let next = if self.shutting_down.is_some() {
            v2::ReadinessState::Draining
        } else {
            v2::ReadinessState::Ready
        };
        let changed = next != self.state;
        self.state = next;
        let info = self.readiness_info();
        *self.shared.readiness.lock().unwrap() = info;
        if changed {
            let sids: Vec<u64> = self.sessions.keys().copied().collect();
            for sid in sids {
                self.send(sid, M::Readiness(info));
            }
        }
    }

    // ------------------------------------------------------------------ clock

    pub(super) fn tick(&mut self) {
        let now = Instant::now();
        self.poll_exits(now);
        self.lookup_pass();
        self.claim_timers(now);
        self.pump_store_windows();
        self.log_quarantines();
        self.prune_procs();
        self.update_readiness();
        self.refresh_metrics();
        self.flush_overflowed();
    }

    /// Forgets processes that are gone and that nothing refers to any more.
    fn prune_procs(&mut self) {
        let referenced: std::collections::HashSet<ProcKey> = self
            .sessions
            .values()
            .map(|session| (session.instance, session.nonce))
            .chain(self.claims.keys().map(|key| (key.0, key.1)))
            .chain(self.claims.values().filter_map(|claim| claim.source_proc))
            .chain(self.puts.keys().map(|key| (key.0, key.1)))
            .chain(self.agents.values().map(|agent| agent.proc()))
            .chain(
                self.claims
                    .values()
                    .flat_map(|c| c.parties.iter())
                    .chain(self.puts.values().flat_map(|r| r.parties.iter()))
                    .filter_map(|p| match p.owner {
                        super::claims::Owner::Proc(proc) => Some(proc),
                        _ => None,
                    }),
            )
            .collect();
        let now = Instant::now();
        let mut forget = Vec::new();
        let mut unlink = Vec::new();
        for (key, proc) in &self.procs {
            if referenced.contains(key) {
                continue;
            }
            let watched = proc.is_watched();
            if !watched && proc.link.is_some() {
                // A remote process's store connection has nothing left on it.
                unlink.push(*key);
            }
            let keep = if watched {
                !proc.exited
            } else {
                // A remote process cannot be watched; forget it after an hour of silence.
                proc.idle_since
                    .is_none_or(|since| now.duration_since(since) < Duration::from_secs(3600))
            };
            if !keep {
                forget.push(*key);
            }
        }
        for key in unlink {
            self.drop_link(key);
        }
        for key in forget {
            self.drop_link(key);
            self.procs.remove(&key);
        }
    }

    fn poll_exits(&mut self, now: Instant) {
        const PIDFD_FALLBACK_START_POLL_INTERVAL: Duration = Duration::from_millis(250);
        let check_start_time = self.last_proc_start_poll.is_none_or(|prev| {
            now.saturating_duration_since(prev) >= PIDFD_FALLBACK_START_POLL_INTERVAL
        });
        let mut polled_fallback = false;
        let mut exited = Vec::new();
        for (key, proc) in &mut self.procs {
            if !proc.exited {
                if proc.pidfd.is_none() && proc.pid.is_some() && proc.start_time.is_some() {
                    polled_fallback = true;
                }
                if proc.all_watched_exited_with(
                    check_start_time,
                    crate::local::process_start,
                    crate::local::pid_exited,
                ) {
                    proc.exited = true;
                    exited.push(*key);
                }
            }
        }
        if check_start_time && polled_fallback {
            self.last_proc_start_poll = Some(now);
        }
        for key in exited {
            self.proc_exited(key);
        }
    }

    // ------------------------------------------------------------------ metrics

    pub(super) fn count(&mut self, name: &'static str, label: impl Into<String>) {
        *self.counters.entry((name, label.into())).or_insert(0) += 1;
    }

    fn refresh_metrics(&mut self) {
        let info = self.readiness_info();
        let in_flight = self
            .claims
            .values()
            .filter(|claim| !claim.is_terminal())
            .count();
        let entries: usize = self.scopes.values().map(|scope| scope.index.len()).sum();
        let mut text = String::new();
        let mut gauge =
            |name: &str, value: u64| text.push_str(&format!("selene_pool_{name} {value}\n"));
        gauge("state", info.state as u64);
        gauge("ready", u64::from(self.ready()));
        gauge(
            "regions_held",
            u64::from(self.cfg.held.load(std::sync::atomic::Ordering::Acquire)),
        );
        gauge("sessions", self.sessions.len() as u64);
        gauge("index_entries", entries as u64);
        gauge("claims_in_flight", in_flight as u64);
        gauge("claim_records", self.claims.len() as u64);
        gauge("puts_open", self.puts.len() as u64);
        gauge("lookups_queued", self.lookup_queue.len() as u64);
        gauge("quarantined_bytes", self.quarantined_bytes());
        for ((name, label), value) in &self.counters {
            text.push_str(&format!("selene_pool_{name}{{{label}}} {value}\n"));
        }
        if let Some(hub) = &self.cfg.channel {
            let moved = hub.moved();
            for (index, carrier) in ["stream", "rdma"].into_iter().enumerate() {
                text.push_str(&format!(
                    "selene_pool_channel_windows_total{{carrier=\"{carrier}\"}} {}\nselene_pool_channel_bytes_total{{carrier=\"{carrier}\"}} {}\n",
                    moved.windows[index], moved.bytes[index]
                ));
            }
        }
        *self.shared.metrics.lock().unwrap() = text;
    }

    // ------------------------------------------------------------------ shutdown

    fn begin_shutdown(&mut self, done: oneshot::Sender<()>) {
        self.shutting_down = Some(done);
        self.update_readiness();
    }

    fn drained(&self) -> bool {
        self.claims.values().all(|claim| claim.is_terminal())
            && self.channels.is_empty()
            && self.puts.values().all(|put| {
                put.phase == PutPhase::Finished
                    && put.mp.passes == 0
                    // Only a connected owner with a pending fence can still attest.
                    && !put.parties.iter()
                        .filter(|party| party.state == Party::Pending)
                        .filter_map(Participant::window_holder)
                        .any(|proc| self.process_connected(proc))
            })
    }

    fn finish_shutdown(&mut self) {
        if let Some(hub) = &self.cfg.channel {
            hub.shutdown();
        }
        let sids: Vec<u64> = self.sessions.keys().copied().collect();
        for sid in sids {
            self.close_session(
                sid,
                v2::ClosingReason::ClosingShutdown,
                "the manager is shutting down",
            );
        }
        // Keep unfenced processes in the holder file when the next manager reuses the regions.
        let holders: HashSet<_> = self
            .puts
            .values()
            .flat_map(|put| &put.parties)
            .chain(self.claims.values().flat_map(|claim| &claim.parties))
            .filter_map(Participant::window_holder)
            .collect();
        let settled: Vec<_> = self
            .procs
            .keys()
            .filter(|proc| !holders.contains(*proc))
            .copied()
            .collect();
        for proc in settled {
            self.drop_link(proc);
        }
        if let Some(done) = self.shutting_down.take() {
            let _ = done.send(());
        }
    }
}


#[cfg(test)]
mod proc_watch_tests {
    use super::*;
    use std::cell::Cell;

    fn fallback_proc(pid: u32, start_time: Option<u64>) -> Proc {
        Proc {
            pid: Some(pid),
            pidfd: None,
            start_time,
            exited: false,
            claim_hw: 0,
            put_hw: 0,
            idle_since: None,
            link: None,
        }
    }

    #[test]
    fn all_watched_exited_guards_start_time_skips_redundant_kill_and_throttles_proc_reads() {
        // Missing start_time must not read /proc or issue kill(pid, 0).
        let proc_no_start = fallback_proc(1234, None);
        let starts = Cell::new(0);
        let kills = Cell::new(0);
        assert!(!proc_no_start.all_watched_exited_with(
            true,
            |_| {
                starts.set(starts.get() + 1);
                Some(99)
            },
            |_| {
                kills.set(kills.get() + 1);
                true
            },
        ));
        assert_eq!(starts.get(), 0);
        assert_eq!(kills.get(), 0);

        // Matching observed start_time short-circuits without a redundant kill(pid, 0).
        let proc_alive = fallback_proc(1234, Some(42));
        starts.set(0);
        kills.set(0);
        assert!(!proc_alive.all_watched_exited_with(
            true,
            |_| {
                starts.set(starts.get() + 1);
                Some(42)
            },
            |_| {
                kills.set(kills.get() + 1);
                false
            },
        ));
        assert_eq!(starts.get(), 1);
        assert_eq!(kills.get(), 0);

        // Different observed start_time detects PID reuse immediately without kill(pid, 0).
        starts.set(0);
        kills.set(0);
        assert!(proc_alive.all_watched_exited_with(
            true,
            |_| {
                starts.set(starts.get() + 1);
                Some(43)
            },
            |_| {
                kills.set(kills.get() + 1);
                false
            },
        ));
        assert_eq!(starts.get(), 1);
        assert_eq!(kills.get(), 0);

        // Unreadable /proc/<pid>/stat falls back to pid_exited.
        starts.set(0);
        kills.set(0);
        assert!(proc_alive.all_watched_exited_with(
            true,
            |_| {
                starts.set(starts.get() + 1);
                None
            },
            |_| {
                kills.set(kills.get() + 1);
                true
            },
        ));
        assert_eq!(starts.get(), 1);
        assert_eq!(kills.get(), 1);

        // Non-cadence 10 ms ticks skip /proc/<pid>/stat and only run cheap pid_exited.
        starts.set(0);
        kills.set(0);
        assert!(!proc_alive.all_watched_exited_with(
            false,
            |_| {
                starts.set(starts.get() + 1);
                Some(42)
            },
            |_| {
                kills.set(kills.get() + 1);
                false
            },
        ));
        assert_eq!(starts.get(), 0);
        assert_eq!(kills.get(), 1);
    }
}
