/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank agents: the attachments of the peer ranks of a multi-process instance.
//!
//! Rank 0 opens the instance's one session (with a `rank_secret`) and decides everything.
//! Each other rank attaches here with `Rank` to move its own slice of the windows. An
//! agent is its own party: what it may still be touching is tracked under its own process
//! key `(instance_id, agent_nonce)`, never under "rank r", so a replacement attachment
//! neither inherits nor clears its predecessor's obligations.

use super::{
    claims::Party,
    core::{Core, Nonce, OpenPeer, ProcKey},
    index::InstanceId,
};
use crate::proto::v2;
use std::time::Instant;
use tokio::sync::mpsc;

/// What a rank-0 session says about its instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Ranks {
    pub world: u32,
    pub secret: [u8; 32],
}

/// One attached peer rank.
pub(super) struct Agent {
    pub aid: u64,
    pub instance: InstanceId,
    /// The rank-0 process this agent serves.
    pub rank0: Nonce,
    pub rank: u32,
    /// The agent's own process identity.
    pub nonce: Nonce,
    pub mode: v2::RankMode,
    /// The session that was rank 0's is gone or superseded: no transfer is granted, and the
    /// agent is here only to discharge what it may still be touching.
    pub drain_only: bool,
    pub tx: mpsc::Sender<v2::RankServerMessage>,
    pub goodbye: Option<bool>,
}

impl Agent {
    pub(super) fn proc(&self) -> ProcKey {
        (self.instance, self.nonce)
    }
}

/// Constant-time equality of two secrets.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

impl Core {
    fn rank_refuse(
        &self,
        tx: &mpsc::Sender<v2::RankServerMessage>,
        status: v2::RankAttachStatus,
    ) -> Option<u64> {
        let _ = tx.try_send(v2::RankServerMessage {
            m: Some(v2::rank_server_message::M::Attached(v2::RankAttached {
                codec: None,
                status: status as i32,
                generation: 0,
                mode: v2::RankMode::Unspecified as i32,
            })),
        });
        None
    }

    /// The live session of `instance` run by process `rank0`, if it is a multi-process one.
    fn rank0_session(&self, instance: InstanceId, rank0: Nonce) -> Option<u64> {
        let sid = self.instances.get(&instance)?.current?;
        let session = self.sessions.get(&sid)?;
        (session.nonce == rank0 && session.ranks.is_some()).then_some(sid)
    }

    /// An agent opens its stream. Returns its id when attached.
    pub(super) fn rank_open(
        &mut self,
        peer: OpenPeer,
        attach: v2::RankAttach,
        tx: mpsc::Sender<v2::RankServerMessage>,
    ) -> Option<u64> {
        use v2::RankAttachStatus as S;
        if self.shutting_down.is_some() || self.state == v2::ReadinessState::Draining {
            return self.rank_refuse(&tx, S::RankNoSession);
        }
        if attach.manager_incarnation != self.incarnation {
            return self.rank_refuse(&tx, S::RankStaleManager);
        }
        let (Ok(instance), Ok(rank0), Ok(nonce)) = (
            InstanceId::try_from(attach.instance_id.as_slice()),
            Nonce::try_from(attach.rank0_nonce.as_slice()),
            Nonce::try_from(attach.agent_nonce.as_slice()),
        ) else {
            return self.rank_refuse(&tx, S::RankBadRank);
        };
        let Some(sid) = self.rank0_session(instance, rank0) else {
            return self.rank_refuse(&tx, S::RankNoSession);
        };
        let ranks = self.sessions[&sid].ranks.as_ref().expect("checked");
        let (secret, world) = (ranks.secret, ranks.world);
        if !same(&secret, &attach.rank_secret) {
            return self.rank_refuse(&tx, S::RankBadSecret);
        }
        if attach.rank == 0 || attach.rank >= world {
            return self.rank_refuse(&tx, S::RankBadRank);
        }
        let Ok(offered_codec) = flare_selene::shared::packed::canonical_caps(attach.codec.as_ref())
        else {
            return self.rank_refuse(&tx, S::RankBadRank);
        };
        if offered_codec != self.sessions[&sid].offered_codec {
            return self.rank_refuse(&tx, S::RankBadRank);
        }
        let shm_capable = peer.shared_memory(self.euid, self.egid);
        let rank0_shm = self.sessions[&sid].shm;
        let shm = shm_capable && rank0_shm;
        let mode = if shm {
            v2::RankMode::RankShared
        } else {
            v2::RankMode::RankChannel
        };
        if mode == v2::RankMode::RankChannel && self.cfg.channel.is_none() {
            return self.rank_refuse(&tx, S::RankNoDataListener);
        }

        let key = (instance, nonce);
        // A rank that copies through shared windows is a holder across a manager restart
        // (PROTOCOL.md 8.6) even if it never puts, so its store connection is made now.
        // Channel-only attachments settle any prior-run hold without registering a new
        // shared-memory hold. Complete fallible store admission before mutating `procs`
        // or superseding any live agent.
        let staged_shm = if shm {
            let scope_id = self.sessions[&sid].scope;
            let descriptor = self.scopes[&scope_id].valid.descriptor.clone();
            match self.prepare_shm_admission(key, &peer, &descriptor) {
                Ok(staged) => Some(staged),
                Err(crate::pool::core::ShmAdmissionError::IdentityConflict) => {
                    return self.rank_refuse(&tx, S::RankBadRank);
                }
                Err(crate::pool::core::ShmAdmissionError::Unavailable) => {
                    return self.rank_refuse(&tx, S::RankNoSession);
                }
            }
        } else {
            match self.verify_unshared_admission(key, &peer) {
                Ok(()) => {}
                Err(crate::pool::core::ShmAdmissionError::IdentityConflict) => {
                    return self.rank_refuse(&tx, S::RankBadRank);
                }
                Err(crate::pool::core::ShmAdmissionError::Unavailable) => {
                    return self.rank_refuse(&tx, S::RankNoSession);
                }
            }
            if shm_capable && !self.settle_prior_holder(peer.pid, Some(nonce)) {
                return self.rank_refuse(&tx, S::RankNoSession);
            }
            None
        };

        let entry = self
            .procs
            .entry(key)
            .or_insert_with(|| crate::pool::core::Proc {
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

        // A new attachment of this rank supersedes the live one: that one stays here as a
        // drain-only party, so what it may still touch is not forgotten.
        let held: Vec<u64> = self
            .agents
            .values()
            .filter(|a| {
                a.instance == instance && a.rank0 == rank0 && a.rank == attach.rank && !a.drain_only
            })
            .map(|a| a.aid)
            .collect();
        for aid in held {
            self.rank_detach(
                aid,
                v2::ClosingReason::ClosingSuperseded,
                "a newer agent attached",
            );
        }

        self.next_session += 1;
        let aid = self.next_session;
        self.agents.insert(
            aid,
            Agent {
                aid,
                instance,
                rank0,
                rank: attach.rank,
                nonce,
                mode,
                drain_only: false,
                tx: tx.clone(),
                goodbye: None,
            },
        );
        let _ = tx.try_send(v2::RankServerMessage {
            m: Some(v2::rank_server_message::M::Attached(v2::RankAttached {
                codec: self.sessions[&sid].codec.clone(),
                status: S::RankOk as i32,
                generation: aid,
                mode: mode as i32,
            })),
        });
        Some(aid)
    }

    /// A message of an attached agent.
    pub(super) fn rank_message(&mut self, aid: u64, message: v2::RankClientMessage) {
        use v2::rank_client_message::M;
        let Some(agent) = self.agents.get_mut(&aid) else {
            return;
        };
        let proc = agent.proc();
        match message.m {
            Some(M::Attach(_)) | None => {
                // A second attach, or an empty message, is a protocol violation.
                self.rank_detach(
                    aid,
                    v2::ClosingReason::ClosingProtocolViolation,
                    "bad message",
                );
            }
            Some(M::Goodbye(goodbye)) => {
                agent.goodbye = Some(goodbye.quiesced);
                if goodbye.quiesced {
                    self.party_quiesced(proc);
                }
            }
            Some(M::Fence(fence)) => {
                let party = match v2::FenceOutcome::try_from(fence.outcome) {
                    Ok(v2::FenceOutcome::Drained) => Party::Drained,
                    Ok(v2::FenceOutcome::Quarantined) => Party::Quarantined,
                    _ => {
                        self.rank_detach(
                            aid,
                            v2::ClosingReason::ClosingProtocolViolation,
                            "fence without an outcome",
                        );
                        return;
                    }
                };
                self.agent_fence_by_id(Some(aid), proc, fence.kind, fence.id, party);
            }
        }
    }

    /// The agent's stream ended.
    pub(super) fn rank_closed(&mut self, aid: u64) {
        let Some(agent) = self.agents.remove(&aid) else {
            return;
        };
        let proc = agent.proc();
        if agent.goodbye == Some(true) {
            self.party_quiesced(proc);
        }
        if !agent.drain_only {
            self.agent_gone(proc);
        }
        if let Some(entry) = self.procs.get_mut(&proc) {
            entry.idle_since = Some(Instant::now());
        }
    }

    /// Stop granting this agent anything and ask it to drain. It stays as a party until it
    /// attests, ends, or its process is confirmed gone.
    pub(super) fn rank_detach(&mut self, aid: u64, reason: v2::ClosingReason, detail: &str) {
        let Some(agent) = self.agents.get_mut(&aid) else {
            return;
        };
        let was_live = !agent.drain_only;
        let proc = agent.proc();
        agent.drain_only = true;
        let _ = agent.tx.try_send(v2::RankServerMessage {
            m: Some(v2::rank_server_message::M::Closing(v2::RankClosing {
                reason: reason as i32,
                detail: detail.to_string(),
            })),
        });
        if was_live {
            self.agent_gone(proc);
        }
    }

    /// Rank 0's session ended: its agents drain and nothing new is granted to them.
    pub(super) fn rank0_lost(&mut self, instance: InstanceId, rank0: Nonce) {
        let live: Vec<u64> = self
            .agents
            .values()
            .filter(|a| a.instance == instance && a.rank0 == rank0 && !a.drain_only)
            .map(|a| a.aid)
            .collect();
        for aid in live {
            self.rank_detach(
                aid,
                v2::ClosingReason::ClosingStaleSession,
                "rank 0 is gone",
            );
        }
    }

    /// Whether every peer rank of the multi-process session `sid` is attached and live.
    pub(super) fn ranks_ready(&self, sid: u64) -> bool {
        let Some(session) = self.sessions.get(&sid) else {
            return false;
        };
        let Some(ranks) = &session.ranks else {
            return true;
        };
        (1..ranks.world).all(|rank| {
            self.agents.values().any(|a| {
                a.instance == session.instance
                    && a.rank0 == session.nonce
                    && a.rank == rank
                    && !a.drain_only
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arena::Arena, pool::core::PoolConfig};
    use v2::{RankAttachStatus as S, rank_server_message::M};

    const INSTANCE: InstanceId = [7; 16];
    const RANK0: Nonce = [1; 16];
    const SECRET: [u8; 32] = [9; 32];

    fn core() -> Core {
        let (core, _handle, _events) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(1 << 20).unwrap(),
            None,
        );
        core
    }

    fn scope(world: usize) -> v2::Scope {
        v2::Scope {
            model_identity: vec![1; 32],
            layout_fingerprint: vec![2; 16],
            geometry: Some(v2::Geometry {
                page_tokens: 64,
                ranks: vec![
                    v2::RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    };
                    world
                ],
                page_record_bytes: world as u64 * 4096,
                row_record_bytes: world as u64 * 4096,
            }),
        }
    }

    fn unix(core: &Core) -> OpenPeer {
        OpenPeer {
            unix: true,
            pid: std::process::id(),
            uid: core.euid,
            gid: core.egid,
            pidfd: None,
        }
    }

    fn tcp() -> OpenPeer {
        OpenPeer {
            unix: false,
            pid: 0,
            uid: 0,
            gid: 0,
            pidfd: None,
        }
    }

    /// Opens rank 0 of a `world`-rank instance as process `nonce`.
    fn open_rank0(core: &mut Core, world: usize, nonce: Nonce, peer: OpenPeer) -> u64 {
        open_rank0_with(core, world, nonce, peer).0
    }

    fn open_rank0_with(
        core: &mut Core,
        world: usize,
        nonce: Nonce,
        peer: OpenPeer,
    ) -> (u64, mpsc::Receiver<v2::ServerMessage>) {
        open_rank0_offer(core, world, nonce, peer, None)
    }

    fn open_rank0_offer(
        core: &mut Core,
        world: usize,
        nonce: Nonce,
        peer: OpenPeer,
        codec: Option<v2::CodecCaps>,
    ) -> (u64, mpsc::Receiver<v2::ServerMessage>) {
        let (tx, rx) = mpsc::channel(64);
        let sid = core
            .open(
                peer,
                v2::OpenSession {
                    codec,
                    manager_incarnation: core.incarnation,
                    instance_id: INSTANCE.to_vec(),
                    scope: Some(scope(world)),
                    process_nonce: nonce.to_vec(),
                    export_slots: 2,
                    claim_slots: 2,
                    rank_secret: SECRET.to_vec(),
                },
                tx,
            )
            .expect("rank 0 opens");
        (sid, rx)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn pid_zero_without_pidfd_gets_no_shared_memory() {
        let mut core = core();
        let mut peer = unix(&core);
        peer.pid = 0;
        let sid = open_rank0(&mut core, 2, RANK0, peer.clone());
        assert!(!core.sessions[&sid].shm);
        assert_eq!(core.sessions[&sid].export_slots, 0);
        let visible = unix(&core);
        open_rank0(&mut core, 2, RANK0, visible);
        let (aid, got) = join(&mut core, attach(1, 2), peer);
        assert!(aid.is_none());
        assert_eq!(status(&got), S::RankNoDataListener);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn pid_zero_rank_watches_peer_pidfd() {
        let mut core = core();
        let rank0 = unix(&core);
        open_rank0(&mut core, 2, RANK0, rank0);
        let mut peer = unix(&core);
        peer.pid = 0;
        let pidfd = std::sync::Arc::new(crate::local::watch_pid(std::process::id()).0.unwrap());
        peer.pidfd = Some(pidfd.clone());
        let (aid, got) = join(&mut core, attach(1, 2), peer);
        assert!(aid.is_some());
        assert_eq!(status(&got), S::RankOk);
        let proc = &core.procs[&(INSTANCE, [2; 16])];
        assert!(proc.pid.is_none());
        assert!(std::sync::Arc::ptr_eq(proc.pidfd.as_ref().unwrap(), &pidfd));
        assert_eq!(core.agents[&aid.unwrap()].mode, v2::RankMode::RankShared);
    }

    fn attach(rank: u32, nonce: u8) -> v2::RankAttach {
        v2::RankAttach {
            codec: None,
            manager_incarnation: 0,
            instance_id: INSTANCE.to_vec(),
            rank0_nonce: RANK0.to_vec(),
            rank,
            agent_nonce: vec![nonce; 16],
            rank_secret: SECRET.to_vec(),
        }
    }

    fn join(core: &mut Core, mut a: v2::RankAttach, peer: OpenPeer) -> (Option<u64>, Vec<M>) {
        a.manager_incarnation = core.incarnation;
        let (tx, mut rx) = mpsc::channel(16);
        let aid = core.rank_open(peer, a, tx);
        let mut got = Vec::new();
        while let Ok(message) = rx.try_recv() {
            got.extend(message.m);
        }
        std::mem::forget(rx);
        (aid, got)
    }

    fn status(messages: &[M]) -> S {
        match messages.first() {
            Some(M::Attached(a)) => S::try_from(a.status).unwrap(),
            other => panic!("expected an Attached, got {other:?}"),
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn different_raw_fallback_offers_cannot_attach_to_one_instance() {
        let mut core = core();
        let peer = unix(&core);
        open_rank0(&mut core, 2, RANK0, peer);
        let mut rank = attach(1, 5);
        rank.codec = Some(v2::CodecCaps {
            envelope_revision: 3,
            receive_profiles: Vec::new(),
        });
        let peer = unix(&core);
        let (agent, messages) = join(&mut core, rank, peer);
        assert_eq!(status(&messages), S::RankBadRank);
        assert!(agent.is_none());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn rank_caps_must_match_before_superseding_an_attachment() {
        let mut core = core();
        let peer = unix(&core);
        let mut first = attach(1, 5);
        let caps = v2::CodecCaps {
            envelope_revision: 4,
            receive_profiles: vec![vec![3; 32]],
        };
        open_rank0_offer(&mut core, 2, RANK0, peer, Some(caps.clone()));
        first.codec = Some(caps);
        let peer = unix(&core);
        let (agent, messages) = join(&mut core, first.clone(), peer);
        assert_eq!(status(&messages), S::RankOk);
        let peer = unix(&core);
        first.codec = None;
        let (replacement, messages) = join(&mut core, first, peer);
        assert_eq!(status(&messages), S::RankBadRank);
        assert!(replacement.is_none());
        let agent = agent.unwrap();
        assert!(!core.agents[&agent].drain_only);

        let peer = unix(&core);
        let replacement = open_rank0(&mut core, 2, RANK0, peer);
        assert!(core.agents[&agent].drain_only);
        assert!(!core.ranks_ready(replacement));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_attach_is_checked_against_the_session_secret_and_rank() {
        let mut core = core();
        let peer = unix(&core);
        open_rank0(&mut core, 3, RANK0, peer);
        let me = unix(&core);

        let mut bad = attach(1, 1);
        bad.rank_secret = vec![0; 32];
        assert_eq!(
            status(&join(&mut core, bad, me.clone()).1),
            S::RankBadSecret
        );
        assert_eq!(
            status(&join(&mut core, attach(0, 1), me.clone()).1),
            S::RankBadRank
        );
        assert_eq!(
            status(&join(&mut core, attach(3, 1), me.clone()).1),
            S::RankBadRank
        );
        let mut stale = attach(1, 1);
        stale.rank0_nonce = vec![5; 16];
        assert_eq!(
            status(&join(&mut core, stale, me.clone()).1),
            S::RankNoSession
        );
        let mut other = attach(1, 1);
        other.instance_id = vec![8; 16];
        assert_eq!(
            status(&join(&mut core, other, me.clone()).1),
            S::RankNoSession
        );

        let (aid, got) = join(&mut core, attach(1, 1), me.clone());
        assert!(aid.is_some());
        assert_eq!(status(&got), S::RankOk);
        let M::Attached(a) = &got[0] else { panic!() };
        assert_eq!(a.mode, v2::RankMode::RankShared as i32);
        assert_eq!(a.generation, aid.unwrap());

        // A stale manager incarnation is told so.
        let (tx, mut rx) = mpsc::channel(4);
        let mut old = attach(2, 2);
        old.manager_incarnation = core.incarnation ^ 2;
        assert!(core.rank_open(me, old, tx).is_none());
        assert_eq!(
            status(&[rx.try_recv().unwrap().m.unwrap()]),
            S::RankStaleManager
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn claims_wait_for_every_peer_rank() {
        let mut core = core();
        let me = unix(&core);
        let sid = open_rank0(&mut core, 3, RANK0, me.clone());
        assert!(!core.ranks_ready(sid));
        let (one, _) = join(&mut core, attach(1, 1), me.clone());
        assert!(!core.ranks_ready(sid));
        let (two, _) = join(&mut core, attach(2, 2), me.clone());
        assert!(core.ranks_ready(sid));
        core.rank_closed(two.unwrap());
        assert!(
            !core.ranks_ready(sid),
            "a rank that detached gates claims again"
        );
        let (two, _) = join(&mut core, attach(2, 3), me.clone());
        assert!(core.ranks_ready(sid));
        core.rank_closed(one.unwrap());
        core.rank_closed(two.unwrap());
        assert!(!core.ranks_ready(sid));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_claim_while_the_regions_are_held_is_refused_distinctly_and_then_served() {
        let mut core = core();
        let me = unix(&core);
        let (sid, mut rx) = open_rank0_with(&mut core, 2, RANK0, me.clone());
        core.state = v2::ReadinessState::Ready;
        core.cfg
            .held
            .store(true, std::sync::atomic::Ordering::Release);
        while rx.try_recv().is_ok() {}
        let claim = |id| v2::Claim {
            claim_id: id,
            tier: v2::Tier::Nvme as i32,
            key: Some(v2::PrefixKey {
                consumed_tokens: 64,
                digest: vec![1; 16],
            }),
            mode: v2::CopyMode::SharedWindows as i32,
            ..Default::default()
        };
        core.claim(sid, claim(1)).unwrap();
        let Some(v2::server_message::M::ClaimTerminal(t)) = rx.try_recv().unwrap().m else {
            panic!("no terminal");
        };
        assert_eq!(t.reason, v2::ClaimReason::RegionsHeld as i32);
        assert!(!t.fence_required);
        // Once the hold ends the same claim gets past the gate (and is refused for what it names).
        core.cfg
            .held
            .store(false, std::sync::atomic::Ordering::Release);
        core.claim(sid, claim(2)).unwrap();
        let Some(v2::server_message::M::ClaimTerminal(t)) = rx.try_recv().unwrap().m else {
            panic!("no terminal");
        };
        assert_ne!(t.reason, v2::ClaimReason::RegionsHeld as i32);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_claim_or_put_of_an_instance_with_a_rank_missing_is_refused_at_once() {
        let mut core = core();
        let me = unix(&core);
        let (sid, mut rx) = open_rank0_with(&mut core, 2, RANK0, me.clone());
        core.state = v2::ReadinessState::Ready;
        while rx.try_recv().is_ok() {}
        core.claim(
            sid,
            v2::Claim {
                claim_id: 1,
                tier: v2::Tier::Nvme as i32,
                key: Some(v2::PrefixKey {
                    consumed_tokens: 64,
                    digest: vec![1; 16],
                }),
                mode: v2::CopyMode::SharedWindows as i32,
                ..Default::default()
            },
        )
        .unwrap();
        let Some(v2::server_message::M::ClaimTerminal(t)) = rx.try_recv().unwrap().m else {
            panic!("no terminal");
        };
        assert_eq!(t.state, v2::ClaimState::Failed as i32);
        assert_eq!(t.reason, v2::ClaimReason::RanksDetached as i32);
        assert!(!t.fence_required);
        core.put_begin(
            sid,
            v2::PutBegin {
                put_id: 1,
                mode: v2::CopyMode::SharedWindows as i32,
                ..Default::default()
            },
        )
        .unwrap();
        let Some(v2::server_message::M::PutRefused(r)) = rx.try_recv().unwrap().m else {
            panic!("no refusal");
        };
        assert_eq!(r.reason, v2::Reason::PutNotReady as i32);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_replacement_agent_does_not_replace_the_obligations_of_the_old_one() {
        let mut core = core();
        let me = unix(&core);
        let sid = open_rank0(&mut core, 2, RANK0, me.clone());
        let (old, _) = join(&mut core, attach(1, 1), me.clone());
        let (new, got) = join(&mut core, attach(1, 2), me.clone());
        assert_eq!(status(&got), S::RankOk);
        let (old, new) = (old.unwrap(), new.unwrap());
        assert!(
            core.agents[&old].drain_only,
            "the predecessor only drains now"
        );
        assert!(!core.agents[&new].drain_only);
        assert!(core.ranks_ready(sid));
        // Two distinct party identities: the replacement never stands in for the old one.
        assert_ne!(core.agents[&old].proc(), core.agents[&new].proc());
        assert!(core.procs.contains_key(&core.agents[&old].proc()));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn when_rank_zero_ends_existing_agents_only_drain_and_new_attachments_are_refused() {
        let mut core = core();
        let me = unix(&core);
        let sid = open_rank0(&mut core, 2, RANK0, me.clone());
        let (aid, _) = join(&mut core, attach(1, 1), me.clone());
        let aid = aid.unwrap();
        core.session_lost(sid);
        assert!(core.agents[&aid].drain_only);
        // The existing stream may drain, but a new attachment needs a live session.
        assert_eq!(
            status(&join(&mut core, attach(1, 4), me.clone()).1),
            S::RankNoSession
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_same_process_reconnecting_keeps_its_agents_and_another_process_does_not() {
        let mut core = core();
        let me = unix(&core);
        open_rank0(&mut core, 2, RANK0, me.clone());
        let (aid, _) = join(&mut core, attach(1, 1), me.clone());
        let aid = aid.unwrap();
        // The same process opens a second session.
        let second = open_rank0(&mut core, 2, RANK0, me.clone());
        assert!(!core.agents[&aid].drain_only, "a reconnect keeps the agent");
        assert!(core.ranks_ready(second));
        // Another process takes the instance over.
        let other = [2u8; 16];
        let third = open_rank0(&mut core, 2, other, me.clone());
        assert!(
            core.agents[&aid].drain_only,
            "the old process's agent only drains"
        );
        assert!(!core.ranks_ready(third));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_remote_agent_needs_the_data_listener_and_a_single_process_open_is_refused_malformed()
    {
        let mut core = core();
        let me = unix(&core);
        open_rank0(&mut core, 2, RANK0, me.clone());
        // No data listener: a network agent cannot be served.
        assert_eq!(
            status(&join(&mut core, attach(1, 1), tcp()).1),
            S::RankNoDataListener
        );
        // A short secret, or one rank only, is an invalid scope.
        let (tx, mut rx) = mpsc::channel(4);
        let sid = core.open(
            me,
            v2::OpenSession {
                manager_incarnation: core.incarnation,
                instance_id: [5; 16].to_vec(),
                scope: Some(scope(1)),
                process_nonce: [3; 16].to_vec(),
                rank_secret: SECRET.to_vec(),
                ..Default::default()
            },
            tx,
        );
        assert!(sid.is_none());
        let Some(v2::server_message::M::Opened(opened)) = rx.try_recv().unwrap().m else {
            panic!()
        };
        assert_eq!(opened.status, v2::OpenStatus::InvalidScope as i32);
    }

    struct Sleeper(std::process::Child);
    impl Sleeper {
        fn spawn() -> Self {
            Self(
                std::process::Command::new("sleep")
                    .arg("60")
                    .spawn()
                    .expect("spawn sleep"),
            )
        }
        fn pid(&self) -> u32 {
            self.0.id()
        }
        fn kill(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    impl Drop for Sleeper {
        fn drop(&mut self) {
            self.kill();
        }
    }

    struct StoreBackedCore {
        core: Core,
        held: std::sync::Arc<std::sync::atomic::AtomicBool>,
        commands: mpsc::Sender<crate::store::StoreCommand>,
        store_thread: Option<std::thread::JoinHandle<()>>,
        shm_dir: std::path::PathBuf,
    }

    impl StoreBackedCore {
        fn start(config: crate::store::Config) -> Self {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let store = loop {
                match crate::store::Store::open(config.clone()) {
                    Ok(store) => break store,
                    Err(err)
                        if err.kind() == std::io::ErrorKind::WouldBlock
                            && std::time::Instant::now() < deadline =>
                    {
                        // Parallel tests spawning `sleep` can briefly inherit the flock fd
                        // between fork() and execve() before O_CLOEXEC closes it.
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(err) => panic!("Store::open failed: {err}"),
                }
            };
            let (shm, staging) = store.pool_view();
            let held = store.held_flag();
            let shm_dir = store.shm_directory();
            let (tx, mut rx) = mpsc::channel::<crate::store::StoreCommand>(64);
            let handle = std::thread::spawn(move || {
                let mut store = store;
                while let Some(command) = rx.blocking_recv() {
                    store.handle(command);
                    store.pump();
                }
            });
            let mut pool_cfg = PoolConfig::default();
            pool_cfg.name = config.name;
            pool_cfg.held = held.clone();
            let (core, _pool_handle, _events) = Core::new(pool_cfg, shm, staging, Some(tx.clone()));
            Self {
                core,
                held,
                commands: tx,
                store_thread: Some(handle),
                shm_dir,
            }
        }

        fn crash(mut self) {
            drop(self.core);
            drop(self.commands);
            if let Some(thread) = self.store_thread.take() {
                thread.join().unwrap();
            }
        }
    }

    fn store_test_config(label: &str) -> (crate::store::Config, std::path::PathBuf, std::path::PathBuf) {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let name = format!(
            "rank-hold-{}-{label}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        let sock = std::env::temp_dir().join(format!("{name}.sock"));
        let mut config = crate::store::Config::dram_only(sock, 1 << 20);
        config.name = name.clone();
        config.staging = 8 << 20;
        let shm_dir = std::path::Path::new(crate::local::SHM_ROOT)
            .join(config.region_name().unwrap());
        let shm_lock = std::path::Path::new(crate::local::SHM_ROOT).join(format!("{name}.lock"));
        (config, shm_dir, shm_lock)
    }

    struct ShmCleanup(std::path::PathBuf, std::path::PathBuf);
    impl Drop for ShmCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
            let _ = std::fs::remove_file(&self.1);
        }
    }

    fn peer_with_pid(core: &Core, pid: u32) -> OpenPeer {
        OpenPeer {
            unix: true,
            pid,
            uid: core.euid,
            gid: core.egid,
            pidfd: None,
        }
    }

    fn peer_pid_zero_for_child(core: &Core, child_pid: u32) -> OpenPeer {
        let (pidfd, exited) = crate::local::watch_pid(child_pid);
        assert!(!exited, "child must be alive");
        OpenPeer {
            unix: true,
            pid: 0,
            uid: core.euid,
            gid: core.egid,
            pidfd: Some(std::sync::Arc::new(pidfd.expect("pidfd_open supported"))),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn channel_reattachment_requires_verified_process_identity() {
        let (config, shm_dir, shm_lock) = store_test_config("channel-identity");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let rank0 = Sleeper::spawn();
        let holder = Sleeper::spawn();
        let other = Sleeper::spawn();
        let mut live = StoreBackedCore::start(config);
        let rank0_peer = peer_with_pid(&live.core, rank0.pid());
        let sid = open_rank0(&mut live.core, 2, RANK0, rank0_peer);
        let holder_peer = peer_with_pid(&live.core, holder.pid());
        let (holder_aid, got) = join(&mut live.core, attach(1, 0x51), holder_peer);
        let holder_aid = holder_aid.expect("shared rank holder attaches");
        assert_eq!(status(&got), S::RankOk);

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (hub, _events) = crate::data::channel::Hub::start(
            &tokio::runtime::Handle::current(),
            listener,
            std::sync::Arc::new(crate::regions::LocalRegions::new(
                Arena::new(1 << 20).unwrap(),
                Arena::new(1 << 20).unwrap(),
            )),
            None,
            64,
            None,
        )
        .unwrap();
        live.core.cfg.channel = Some(hub);

        let mut foreign = peer_with_pid(&live.core, other.pid());
        foreign.uid = foreign.uid.wrapping_add(1);
        let (tx, mut rx) = mpsc::channel(8);
        let refused = live.core.open(
            foreign,
            v2::OpenSession {
                manager_incarnation: live.core.incarnation,
                instance_id: INSTANCE.to_vec(),
                scope: Some(scope(2)),
                process_nonce: RANK0.to_vec(),
                export_slots: 2,
                claim_slots: 2,
                rank_secret: SECRET.to_vec(),
                ..Default::default()
            },
            tx,
        );
        assert!(refused.is_none());
        let Some(v2::server_message::M::Opened(opened)) = rx.try_recv().unwrap().m else {
            panic!("expected foreign channel session refusal");
        };
        assert_eq!(opened.status, v2::OpenStatus::InvalidScope as i32);
        assert_eq!(live.core.instances[&INSTANCE].current, Some(sid));

        let mut spoofed_peer = peer_with_pid(&live.core, other.pid());
        spoofed_peer.uid = spoofed_peer.uid.wrapping_add(1);
        let (spoofed, got_spoofed) = join(&mut live.core, attach(1, 0x51), spoofed_peer);
        assert!(spoofed.is_none());
        assert_eq!(status(&got_spoofed), S::RankBadRank);
        assert!(!live.core.agents[&holder_aid].drain_only);

        let mut same_rank0 = peer_with_pid(&live.core, rank0.pid());
        same_rank0.uid = same_rank0.uid.wrapping_add(1);
        let (tx, _rx) = mpsc::channel(8);
        let channel_sid = live.core.open(
            same_rank0,
            v2::OpenSession {
                manager_incarnation: live.core.incarnation,
                instance_id: INSTANCE.to_vec(),
                scope: Some(scope(2)),
                process_nonce: RANK0.to_vec(),
                export_slots: 2,
                claim_slots: 2,
                rank_secret: SECRET.to_vec(),
                ..Default::default()
            },
            tx,
        );
        let channel_sid = channel_sid.expect("the same visible process may use a channel");
        assert!(!live.core.sessions[&channel_sid].shm);

        let mut same_holder_peer = peer_with_pid(&live.core, holder.pid());
        same_holder_peer.uid = same_holder_peer.uid.wrapping_add(1);
        let (same_holder, got_same) = join(&mut live.core, attach(1, 0x51), same_holder_peer);
        assert!(same_holder.is_some());
        assert_eq!(status(&got_same), S::RankOk);
        live.crash();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn visible_pid_start_conflict_cannot_reuse_a_recorded_holder() {
        let (config, shm_dir, shm_lock) = store_test_config("visible-start-conflict");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let rank0 = Sleeper::spawn();
        let mut live = StoreBackedCore::start(config);
        let rank0_peer = peer_with_pid(&live.core, rank0.pid());
        let sid = open_rank0(&mut live.core, 2, RANK0, rank0_peer);
        let proc = live.core.procs.get_mut(&(INSTANCE, RANK0)).unwrap();
        proc.start_time = proc.start_time.map(|start| start.wrapping_add(1));
        proc.pidfd = None;
        assert!(proc.pidfd.is_none());

        let (tx, mut rx) = mpsc::channel(8);
        let reattach_peer = peer_with_pid(&live.core, rank0.pid());
        let refused = live.core.open(
            reattach_peer,
            v2::OpenSession {
                manager_incarnation: live.core.incarnation,
                instance_id: INSTANCE.to_vec(),
                scope: Some(scope(2)),
                process_nonce: RANK0.to_vec(),
                export_slots: 2,
                claim_slots: 2,
                rank_secret: SECRET.to_vec(),
                ..Default::default()
            },
            tx,
        );
        assert!(refused.is_none());
        let Some(v2::server_message::M::Opened(opened)) = rx.try_recv().unwrap().m else {
            panic!("expected PID start-time refusal");
        };
        assert_eq!(opened.status, v2::OpenStatus::InvalidScope as i32);
        assert_eq!(live.core.instances[&INSTANCE].current, Some(sid));
        live.crash();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn shared_memory_rank_agent_holds_reused_regions_when_it_outlives_rank_zero() {
        let (config, shm_dir, shm_lock) = store_test_config("outlives-rank0");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let mut rank0_proc = Sleeper::spawn();
        let mut agent_proc = Sleeper::spawn();

        let mut first = StoreBackedCore::start(config.clone());
        let p0 = peer_with_pid(&first.core, rank0_proc.pid());
        let p1 = peer_with_pid(&first.core, agent_proc.pid());
        let sid0 = open_rank0(&mut first.core, 2, RANK0, p0);
        let (aid, got) = join(&mut first.core, attach(1, 11), p1);
        assert_eq!(status(&got), S::RankOk);
        let aid = aid.expect("rank 1 attached");

        // Both rank 0 and the shared-memory rank agent must be recorded in holders.
        let holders_path = first.shm_dir.join("holders");
        let holders_text = std::fs::read_to_string(&holders_path).unwrap();
        assert!(holders_text.contains(&format!("{} ", rank0_proc.pid())), "{holders_text}");
        assert!(holders_text.contains(&format!("{} ", agent_proc.pid())), "{holders_text}");

        // Rank 0 exits (ending its session) and rank 1's stream closes, while rank 1's
        // OS process stays alive (outliving rank 0).
        rank0_proc.kill();
        first.core.session_lost(sid0);
        first.core.rank_closed(aid);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while first.core.procs.contains_key(&(INSTANCE, RANK0)) {
            first.core.tick();
            assert!(std::time::Instant::now() < deadline, "rank 0 exit not observed");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // Flush store commands so the holders file reflects rank 0's removal while keeping rank 1.
        first.commands.send(crate::store::StoreCommand::Tick).await.unwrap();
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        first
            .commands
            .send(crate::store::StoreCommand::Metrics { reply: reply_tx })
            .await
            .unwrap();
        let _ = reply_rx.recv().unwrap();
        let holders_after_r0 = std::fs::read_to_string(&holders_path).unwrap();
        assert!(
            !holders_after_r0.contains(&format!("{} ", rank0_proc.pid())),
            "{holders_after_r0}"
        );
        assert!(
            holders_after_r0.contains(&format!("{} ", agent_proc.pid())),
            "surviving rank agent must remain in holders: {holders_after_r0}"
        );

        // Manager restarts abruptly, reusing the shared regions.
        first.crash();
        let mut second = StoreBackedCore::start(config.clone());
        assert!(
            second.held.load(std::sync::atomic::Ordering::Acquire),
            "restarted manager must hold reused regions for the surviving rank agent"
        );

        // Claims are refused with RegionsHeld while the surviving rank agent is alive.
        let p_new = unix(&second.core);
        let (sid, mut rx) = open_rank0_with(&mut second.core, 2, [0x21; 16], p_new);
        second.core.state = v2::ReadinessState::Ready;
        while rx.try_recv().is_ok() {}
        second
            .core
            .claim(
                sid,
                v2::Claim {
                    claim_id: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        let Some(v2::server_message::M::ClaimTerminal(term)) = rx.try_recv().unwrap().m else {
            panic!("expected ClaimTerminal refusal while regions are held");
        };
        assert_eq!(term.reason, v2::ClaimReason::RegionsHeld as i32);

        // Once the surviving rank agent exits, the restarted manager releases the hold.
        agent_proc.kill();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while second.held.load(std::sync::atomic::Ordering::Acquire) {
            second.commands.send(crate::store::StoreCommand::Tick).await.unwrap();
            assert!(std::time::Instant::now() < deadline, "hold did not clear after agent exit");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        second.crash();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn shared_memory_rank_agent_reconnect_releases_restart_hold() {
        let (config, shm_dir, shm_lock) = store_test_config("reconnect");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let rank0_proc = Sleeper::spawn();
        let agent_proc = Sleeper::spawn();

        let mut first = StoreBackedCore::start(config.clone());
        let p0 = peer_with_pid(&first.core, rank0_proc.pid());
        let p1 = peer_with_pid(&first.core, agent_proc.pid());
        open_rank0(&mut first.core, 2, RANK0, p0);
        let (aid, got) = join(&mut first.core, attach(1, 21), p1);
        assert_eq!(status(&got), S::RankOk);
        assert!(aid.is_some());
        first.crash();

        let mut second = StoreBackedCore::start(config.clone());
        assert!(second.held.load(std::sync::atomic::Ordering::Acquire));

        // Rank 0 reconnecting alone is not enough while rank 1 has not reattached.
        let p0 = peer_with_pid(&second.core, rank0_proc.pid());
        let p1 = peer_with_pid(&second.core, agent_proc.pid());
        open_rank0(&mut second.core, 2, RANK0, p0);
        assert!(
            second.held.load(std::sync::atomic::Ordering::Acquire),
            "hold must stay active until rank 1 also reconnects"
        );

        // Rank 1 reattaching releases the hold immediately.
        let (aid, got) = join(&mut second.core, attach(1, 21), p1);
        assert_eq!(status(&got), S::RankOk);
        assert!(aid.is_some());
        assert!(
            !second.held.load(std::sync::atomic::Ordering::Acquire),
            "hold must release once both rank 0 and rank 1 reconnect"
        );
        second.crash();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn pid_zero_shared_memory_rank_agent_holds_reused_regions_across_restart() {
        let (config, shm_dir, shm_lock) = store_test_config("pid-zero");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let mut rank0_proc = Sleeper::spawn();
        let agent_proc = Sleeper::spawn();
        let agent_nonce = [0x33u8; 16];

        let mut first = StoreBackedCore::start(config.clone());
        let p0 = peer_pid_zero_for_child(&first.core, rank0_proc.pid());
        let p1 = peer_pid_zero_for_child(&first.core, agent_proc.pid());
        let sid0 = open_rank0(&mut first.core, 2, RANK0, p0);
        let (aid, got) = join(&mut first.core, attach(1, 0x33), p1);
        assert_eq!(status(&got), S::RankOk);
        let aid = aid.expect("pid-zero rank 1 attached");

        // Rank 0 exits (ending its session) and rank 1's stream closes, while pid-zero
        // rank 1 stays alive.
        rank0_proc.kill();
        first.core.session_lost(sid0);
        first.core.rank_closed(aid);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while first.core.procs.contains_key(&(INSTANCE, RANK0)) {
            first.core.tick();
            assert!(std::time::Instant::now() < deadline, "pid-zero rank 0 exit not observed");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        first
            .commands
            .send(crate::store::StoreCommand::Metrics { reply: reply_tx })
            .await
            .unwrap();
        let _ = reply_rx.recv().unwrap();
        let holders = std::fs::read_to_string(first.shm_dir.join("holders")).unwrap();
        let agent_hex = format!("0 {:032x}", u128::from_le_bytes(agent_nonce));
        assert!(holders.contains(&agent_hex), "missing pid-zero agent nonce: {holders}");
        first.crash();

        // Restarted manager holds reused regions for the pid-zero agent nonce until it reattaches.
        let mut second = StoreBackedCore::start(config.clone());
        assert!(second.held.load(std::sync::atomic::Ordering::Acquire));
        let new_r0 = Sleeper::spawn();
        let p0 = peer_pid_zero_for_child(&second.core, new_r0.pid());
        let p1 = peer_pid_zero_for_child(&second.core, agent_proc.pid());
        open_rank0(&mut second.core, 2, [0x44; 16], p0);
        assert!(second.held.load(std::sync::atomic::Ordering::Acquire));
        let mut reattach = attach(1, 0x33);
        reattach.rank0_nonce = [0x44; 16].to_vec();
        let (aid, got) = join(&mut second.core, reattach, p1);
        assert_eq!(status(&got), S::RankOk);
        assert!(aid.is_some());
        assert!(
            !second.held.load(std::sync::atomic::Ordering::Acquire),
            "reattaching pid-zero rank agent must clear its restart hold"
        );
        second.crash();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn rank_open_refuses_shared_mode_when_store_holder_registration_fails() {
        let (config, shm_dir, shm_lock) = store_test_config("persist-refuse");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let rank0_proc = Sleeper::spawn();
        let existing_proc = Sleeper::spawn();
        let mut live = StoreBackedCore::start(config);
        let p0 = peer_with_pid(&live.core, rank0_proc.pid());
        let sid = open_rank0(&mut live.core, 2, RANK0, p0);
        assert!(live.core.sessions[&sid].shm, "rank 0 must be on shared memory");

        // Control: an existing agent attaches cleanly with a live store.
        let p_exist = peer_with_pid(&live.core, existing_proc.pid());
        let (existing_aid, got) = join(&mut live.core, attach(1, 0x54), p_exist);
        assert_eq!(status(&got), S::RankOk);
        let existing_aid = existing_aid.expect("control rank 1 attaches");
        assert!(live.core.procs[&(INSTANCE, [0x54; 16])].idle_since.is_none());

        // Obstruct holders.tmp so Local::accept fails on disk persistence while the store is alive.
        let holders_tmp = live.shm_dir.join("holders.tmp");
        std::fs::create_dir(&holders_tmp).unwrap();

        // 1. A brand-new shared rank agent must be refused fail-closed without detaching existing_aid.
        let p_new = peer_with_pid(&live.core, std::process::id());
        let (aid, got) = join(&mut live.core, attach(1, 0x55), p_new);
        assert!(aid.is_none(), "unrecorded shared rank must not attach");
        assert_eq!(status(&got), S::RankNoSession);
        assert!(!live.core.procs.contains_key(&(INSTANCE, [0x55; 16])));
        assert!(
            !live.core.agents[&existing_aid].drain_only,
            "refused attach must not supersede the live rank agent"
        );

        // 2a. A different OS process reusing an already-watched `(instance, nonce)` is refused
        //     terminally (`RankBadRank`) without disturbing the existing proc or live agent.
        let exist_key = (INSTANCE, [0x54; 16]);
        let orig_pid = live.core.procs[&exist_key].pid;
        let p_other = peer_with_pid(&live.core, std::process::id());
        let (aid_conflict, got_conflict) = join(&mut live.core, attach(1, 0x54), p_other);
        assert!(aid_conflict.is_none());
        assert_eq!(status(&got_conflict), S::RankBadRank);
        assert_eq!(live.core.procs[&exist_key].pid, orig_pid);
        assert!(!live.core.agents[&existing_aid].drain_only);

        // 2b. The SAME process reattaching with no store link (for example after store link loss)
        //     failing holder persistence fails closed (`RankNoSession`) and preserves prior state.
        live.core.procs.get_mut(&exist_key).unwrap().link = None;
        let p_same = peer_with_pid(&live.core, existing_proc.pid());
        let (aid2, got2) = join(&mut live.core, attach(1, 0x54), p_same);
        assert!(aid2.is_none());
        assert_eq!(status(&got2), S::RankNoSession);
        let restored = &live.core.procs[&exist_key];
        assert_eq!(restored.pid, orig_pid, "prior pid must be restored on refusal");
        assert!(
            restored.idle_since.is_none(),
            "live proc must not be stamped idle on refusal"
        );
        assert!(!live.core.agents[&existing_aid].drain_only);

        // 3a. A refused rank-0 open on a fresh scope must fail closed WITHOUT installing
        //     the scope, catalog subscription, or store namespace resources.
        let scopes_before = live.core.scopes.len();
        let catalogs_before = live.core.catalogs.len();
        let mut fresh_scope = scope(2);
        fresh_scope.model_identity = [0x99; 32].to_vec();
        let p_r0_new = peer_with_pid(&live.core, std::process::id());
        let (r0_tx, mut r0_rx) = mpsc::channel(8);
        let r0_sid = live.core.open(
            p_r0_new,
            v2::OpenSession {
                manager_incarnation: live.core.incarnation,
                instance_id: [0x56; 16].to_vec(),
                scope: Some(fresh_scope),
                process_nonce: [0x56; 16].to_vec(),
                export_slots: 2,
                claim_slots: 2,
                rank_secret: SECRET.to_vec(),
                ..Default::default()
            },
            r0_tx,
        );
        assert!(r0_sid.is_none(), "unrecorded rank-0 shared session must not open");
        let Some(v2::server_message::M::Opened(opened)) = r0_rx.try_recv().unwrap().m else {
            panic!("expected SessionOpened refusal");
        };
        assert_eq!(opened.status, v2::OpenStatus::ShuttingDown as i32);
        assert!(!live.core.procs.contains_key(&([0x56; 16], [0x56; 16])));
        assert_eq!(live.core.scopes.len(), scopes_before, "refused open must not retain fresh scope");
        assert_eq!(live.core.catalogs.len(), catalogs_before, "refused open must not retain catalog subscription");

        // 3b. A refused rank-0 replacement of a live instance with a different process nonce
        //     must leave the working incumbent session and its live rank agent intact.
        let p_r0_repl = peer_with_pid(&live.core, std::process::id());
        let (repl_tx, mut repl_rx) = mpsc::channel(8);
        let repl_sid = live.core.open(
            p_r0_repl,
            v2::OpenSession {
                manager_incarnation: live.core.incarnation,
                instance_id: INSTANCE.to_vec(),
                scope: Some(scope(2)),
                process_nonce: [0x58; 16].to_vec(),
                export_slots: 2,
                claim_slots: 2,
                rank_secret: SECRET.to_vec(),
                ..Default::default()
            },
            repl_tx,
        );
        assert!(repl_sid.is_none(), "unrecorded rank-0 replacement must be refused");
        let Some(v2::server_message::M::Opened(opened)) = repl_rx.try_recv().unwrap().m else {
            panic!("expected SessionOpened refusal");
        };
        assert_eq!(opened.status, v2::OpenStatus::ShuttingDown as i32);
        assert_eq!(
            live.core.instances.get(&INSTANCE).and_then(|i| i.current),
            Some(sid),
            "refused replacement must not supersede incumbent session"
        );
        assert!(live.core.sessions.contains_key(&sid), "incumbent session must stay open");
        assert!(
            !live.core.agents[&existing_aid].drain_only,
            "refused rank-0 replacement must not detach live rank agent"
        );
        // Exercise the incumbent session with a Lookup and verify it still serves requests.
        let (lookup_tx, mut lookup_rx) = mpsc::channel(8);
        live.core.sessions.get_mut(&sid).unwrap().tx = lookup_tx;
        live.core.handle(crate::pool::core::Event::Message {
            sid,
            message: Box::new(v2::ClientMessage {
                header: Some(v2::Header {
                    manager_incarnation: live.core.incarnation,
                    session_incarnation: sid,
                }),
                m: Some(v2::client_message::M::Lookup(v2::LookupRequest {
                    lookup_id: 42,
                    boundaries: vec![v2::PrefixKey {
                        consumed_tokens: 64,
                        digest: vec![0x11; 16],
                    }],
                    ..Default::default()
                })),
            }),
        });
        live.core.lookup_pass();
        let reply = lookup_rx
            .try_recv()
            .expect("incumbent session must still answer Lookup");
        assert!(
            matches!(reply.m, Some(v2::server_message::M::LookupReply(r)) if r.lookup_id == 42),
            "expected LookupReply(42) from live incumbent session"
        );

        std::fs::remove_dir(&holders_tmp).unwrap();

        // 4a. A retained channel-only link on a MISMATCHED namespace is refused terminally
        //     (`RankBadRank` / `InvalidScope`) so clients do not infinitely retry, and leaves
        //     incumbent sessions/agents untouched.
        let bad_ns_key = (INSTANCE, [0x57; 16]);
        let bad_ns_link = live.core.procs[&(INSTANCE, RANK0)].link.map(|mut l| {
            l.holder_recorded = false;
            l.namespace[0] ^= 0xff;
            l
        });
        live.core.procs.insert(
            bad_ns_key,
            crate::pool::core::Proc {
                pid: None,
                pidfd: None,
                start_time: None,
                exited: false,
                claim_hw: 0,
                put_hw: 0,
                idle_since: None,
                link: bad_ns_link,
            },
        );
        let p_upg = peer_with_pid(&live.core, std::process::id());
        let (upg_aid, upg_got) = join(&mut live.core, attach(1, 0x57), p_upg);
        assert!(upg_aid.is_none());
        assert_eq!(status(&upg_got), S::RankBadRank);
        let p_r0_upg = peer_with_pid(&live.core, std::process::id());
        let (r0_upg_tx, mut r0_upg_rx) = mpsc::channel(8);
        let r0_upg_sid = live.core.open(
            p_r0_upg,
            v2::OpenSession {
                manager_incarnation: live.core.incarnation,
                instance_id: INSTANCE.to_vec(),
                scope: Some(scope(2)),
                process_nonce: [0x57; 16].to_vec(),
                export_slots: 2,
                claim_slots: 2,
                rank_secret: SECRET.to_vec(),
                ..Default::default()
            },
            r0_upg_tx,
        );
        assert!(r0_upg_sid.is_none());
        let Some(v2::server_message::M::Opened(opened)) = r0_upg_rx.try_recv().unwrap().m else {
            panic!("expected SessionOpened refusal");
        };
        assert_eq!(opened.status, v2::OpenStatus::InvalidScope as i32);
        assert_eq!(
            live.core.instances.get(&INSTANCE).and_then(|i| i.current),
            Some(sid),
            "refused mismatched-namespace upgrade must not supersede incumbent session"
        );
        assert!(live.core.sessions.contains_key(&sid));
        assert!(!live.core.agents[&existing_aid].drain_only);

        // 4b. A retained channel-only link on the SAME namespace upgrades in place when
        //     `holders` persistence succeeds: preserves its store connection ID, records the
        //     holder on disk, and fails closed if persistence fails.
        let chan_proc = Sleeper::spawn();
        let chan_key = (INSTANCE, [0x58; 16]);
        let scope_id = live.core.sessions[&sid].scope;
        let desc = live.core.scopes[&scope_id].valid.descriptor.clone();
        let chan_link = live
            .core
            .open_store_link(desc, 0, None, false)
            .expect("open channel-only store link");
        assert!(!chan_link.holder_recorded);
        live.core.procs.insert(
            chan_key,
            crate::pool::core::Proc {
                pid: None,
                pidfd: None,
                start_time: None,
                exited: false,
                claim_hw: 0,
                put_hw: 0,
                idle_since: None,
                link: Some(chan_link),
            },
        );
        // Persistence failure keeps `holder_recorded == false` and refuses cleanly.
        std::fs::create_dir(&holders_tmp).unwrap();
        let p_chan_fail = peer_with_pid(&live.core, chan_proc.pid());
        let (fail_aid, fail_got) = join(&mut live.core, attach(1, 0x58), p_chan_fail);
        assert!(fail_aid.is_none());
        assert_eq!(status(&fail_got), S::RankNoSession);
        assert!(!live.core.procs[&chan_key].link.unwrap().holder_recorded);
        std::fs::remove_dir(&holders_tmp).unwrap();

        // Record an active in-flight put on `chan_link.connection` to verify the in-place
        // holder upgrade preserves outstanding transfers on that connection.
        let inflight_put_key = (INSTANCE, [0x58; 16], 99);
        live.core.puts.insert(
            inflight_put_key,
            crate::pool::store_bridge::PutRec {
                phase: crate::pool::store_bridge::PutPhase::Open,
                link: chan_link,
                transfer: 77,
                pending_windows: 0,
                remaining: 0,
                windows: std::collections::HashMap::new(),
                parties: Vec::new(),
                refused: false,
                key: crate::Key::default(),
                chain_pages: 1,
                row: false,
                packed: false,
                accepted: None,
                legs: Vec::new(),
                deferred_commit: None,
                mp: crate::pool::mp::PutMp {
                    layout: std::sync::Arc::new(
                        flare_selene::shared::SliceLayout::new(&flare_selene::shared::Geometry {
                            page_tokens: 64,
                            ranks: vec![flare_selene::shared::RankPlanes {
                                plane_bytes: vec![4096],
                                row_bytes: 4096,
                            }],
                            page_record_bytes: 4096,
                            row_record_bytes: 4096,
                        })
                        .unwrap(),
                    ),
                    peers: Vec::new(),
                    windows: std::collections::BTreeMap::new(),
                    passes: 0,
                    whole: Vec::new(),
                    row: None,
                },
            },
        );

        // Once persistence succeeds, the retained link upgrades in place on the same connection.
        let p_chan_ok = peer_with_pid(&live.core, chan_proc.pid());
        let (ok_aid, ok_got) = join(&mut live.core, attach(1, 0x58), p_chan_ok);
        assert!(ok_aid.is_some());
        assert_eq!(status(&ok_got), S::RankOk);
        let upgraded = live.core.procs[&chan_key].link.unwrap();
        assert_eq!(upgraded.connection, chan_link.connection);
        assert!(upgraded.holder_recorded);
        assert_eq!(live.core.procs[&chan_key].pid, Some(chan_proc.pid()));
        assert!(
            live.core
                .puts
                .get(&inflight_put_key)
                .is_some_and(|p| !p.refused),
            "in-place channel link upgrade must preserve in-flight transfers without refusing them"
        );
        live.core.puts.remove(&inflight_put_key);
        let holders_after = std::fs::read_to_string(live.shm_dir.join("holders")).unwrap();
        assert!(
            holders_after.contains(&format!("{} ", chan_proc.pid())),
            "upgraded channel link must persist holder on disk: {holders_after}"
        );

        live.crash();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn channel_mode_rank_reconnect_releases_prior_visible_and_pid_zero_holds() {
        let (config, shm_dir, shm_lock) = store_test_config("channel-release");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let rank0_proc = Sleeper::spawn();
        let vis_agent = Sleeper::spawn();
        let pz_agent = Sleeper::spawn();

        // Run 1: rank 0 + visible-pid rank 1 + injected-pidfd pid-zero rank 2 on shared memory.
        let mut first = StoreBackedCore::start(config.clone());
        let p0 = peer_with_pid(&first.core, rank0_proc.pid());
        let p1 = peer_with_pid(&first.core, vis_agent.pid());
        let p2 = peer_pid_zero_for_child(&first.core, pz_agent.pid());
        open_rank0(&mut first.core, 3, RANK0, p0);
        assert_eq!(status(&join(&mut first.core, attach(1, 0x61), p1).1), S::RankOk);
        assert_eq!(status(&join(&mut first.core, attach(2, 0x62), p2).1), S::RankOk);
        first.crash();

        // Run 2: manager restarts with a data channel enabled; rank 0 reconnects over TCP
        // (so rank0_shm == false and reattaching local ranks enter RankChannel mode).
        let mut second = StoreBackedCore::start(config.clone());
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (hub, _chan_events) = crate::data::channel::Hub::start(
            &tokio::runtime::Handle::current(),
            listener,
            std::sync::Arc::new(crate::regions::LocalRegions::new(
                Arena::new(1 << 20).unwrap(),
                Arena::new(1 << 20).unwrap(),
            )),
            None,
            64,
            None,
        )
        .unwrap();
        second.core.cfg.channel = Some(hub);
        assert!(second.held.load(std::sync::atomic::Ordering::Acquire));

        let p0 = peer_with_pid(&second.core, rank0_proc.pid());
        open_rank0(&mut second.core, 3, RANK0, p0);
        assert!(second.held.load(std::sync::atomic::Ordering::Acquire));
        open_rank0(&mut second.core, 3, [0x60; 16], tcp());

        // Settlement write failure for a live visible-PID prior holder must refuse attach
        // instead of returning RankOk while leaving REGIONS_HELD active.
        let holders_tmp = second.shm_dir.join("holders.tmp");
        std::fs::create_dir(&holders_tmp).unwrap();
        let mut a1_fail = attach(1, 0x61);
        a1_fail.rank0_nonce = [0x60; 16].to_vec();
        let p1_fail = peer_with_pid(&second.core, vis_agent.pid());
        let (aid1_fail, got1_fail) = join(&mut second.core, a1_fail, p1_fail);
        assert!(aid1_fail.is_none());
        assert_eq!(status(&got1_fail), S::RankNoSession);
        assert!(
            second.held.load(std::sync::atomic::Ordering::Acquire),
            "failed settlement write must keep prior hold active"
        );
        std::fs::remove_dir(&holders_tmp).unwrap();

        let mut a1 = attach(1, 0x61);
        a1.rank0_nonce = [0x60; 16].to_vec();
        let p1 = peer_with_pid(&second.core, vis_agent.pid());
        let (aid1, got1) = join(&mut second.core, a1, p1);
        assert_eq!(status(&got1), S::RankOk);
        assert_eq!(
            second.core.agents[&aid1.unwrap()].mode,
            v2::RankMode::RankChannel
        );
        assert!(
            second.held.load(std::sync::atomic::Ordering::Acquire),
            "hold must stay active until pid-zero rank 2 also reconnects"
        );

        let mut a2 = attach(2, 0x62);
        a2.rank0_nonce = [0x60; 16].to_vec();
        let p2 = peer_pid_zero_for_child(&second.core, pz_agent.pid());
        let (aid2, got2) = join(&mut second.core, a2, p2);
        assert_eq!(status(&got2), S::RankOk);
        assert_eq!(
            second.core.agents[&aid2.unwrap()].mode,
            v2::RankMode::RankChannel
        );
        assert!(
            !second.held.load(std::sync::atomic::Ordering::Acquire),
            "hold must release once both visible-pid and pid-zero ranks reattach in channel mode"
        );
        second.crash();

        // Run 3: drop rank0_proc (the only shm holder in Run 2) while vis_agent and pz_agent
        // (which attached ONLY in channel mode during Run 2) remain alive. A second restart
        // must NOT hold shared regions for channel-only rank agents.
        drop(rank0_proc);
        let third = StoreBackedCore::start(config);
        assert!(
            !third.held.load(std::sync::atomic::Ordering::Acquire),
            "channel-only rank attachments must not create shared-memory holds across a second restart"
        );
        third.crash();
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn same_proc_reopen_after_goodbye_reuses_store_link_without_leak() {
        let (config, shm_dir, shm_lock) = store_test_config("goodbye-reuse");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let rank0_proc = Sleeper::spawn();
        let mut live = StoreBackedCore::start(config);
        let p0 = peer_with_pid(&live.core, rank0_proc.pid());
        let sid1 = open_rank0(&mut live.core, 2, RANK0, p0);
        let link1 = live.core.procs[&(INSTANCE, RANK0)]
            .link
            .expect("initial shared rank-0 open must record a store link");
        assert!(link1.holder_recorded);

        // Send Goodbye(quiesced = true), then reopen with the exact same (instance, nonce).
        live.core.handle(crate::pool::core::Event::Message {
            sid: sid1,
            message: Box::new(v2::ClientMessage {
                header: Some(v2::Header {
                    manager_incarnation: live.core.incarnation,
                    session_incarnation: sid1,
                }),
                m: Some(v2::client_message::M::Goodbye(v2::Goodbye {
                    quiesced: true,
                })),
            }),
        });
        let p0_reopen = peer_with_pid(&live.core, rank0_proc.pid());
        let sid2 = open_rank0(&mut live.core, 2, RANK0, p0_reopen);
        assert_ne!(sid2, sid1);
        let link2 = live.core.procs[&(INSTANCE, RANK0)]
            .link
            .expect("reopened session must keep recorded store link");
        assert_eq!(
            link2.connection, link1.connection,
            "same-proc reopen after Goodbye(true) must reuse existing store connection without leaking"
        );
        assert!(link2.holder_recorded);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn scope_eviction_unwatches_catalog_and_reopens_cleanly() {
        let (config, shm_dir, shm_lock) = store_test_config("scope-evict");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let mut live = StoreBackedCore::start(config);

        let store_catalog_count = |core: &Core| -> usize {
            let (tx, rx) = tokio::sync::oneshot::channel();
            core.store_send(crate::store::StoreCommand::CatalogCount { reply: tx });
            tokio::task::block_in_place(|| rx.blocking_recv().expect("store catalog count reply"))
        };

        // Fill MAX_SCOPES (64) distinct scopes, closing scopes 0 and 1 so both are empty.
        let mut first_scope = None;
        for i in 0..64u8 {
            let mut sc = scope(2);
            sc.model_identity = [i; 32].to_vec();
            let inst = [i; 16];
            let nonce = [i.wrapping_add(100); 16];
            let p = peer_with_pid(&live.core, std::process::id());
            let (tx, _rx) = mpsc::channel(8);
            let sid = live
                .core
                .open(
                    p,
                    v2::OpenSession {
                        manager_incarnation: live.core.incarnation,
                        instance_id: inst.to_vec(),
                        scope: Some(sc.clone()),
                        process_nonce: nonce.to_vec(),
                        export_slots: 2,
                        claim_slots: 2,
                        rank_secret: SECRET.to_vec(),
                        ..Default::default()
                    },
                    tx,
                )
                .expect("scope within MAX_SCOPES opens");
            if i == 0 {
                first_scope = Some((sc, live.core.sessions[&sid].scope));
                live.core.session_lost(sid);
            } else if i == 1 {
                live.core.session_lost(sid);
            }
        }
        assert_eq!(live.core.scopes.len(), 64);
        assert_eq!(live.core.catalogs.len(), 64);
        assert_eq!(store_catalog_count(&live.core), 64);
        let (sc0, id0) = first_scope.unwrap();
        assert!(live.core.catalogs.contains(&id0));

        // Opening a 65th scope evicts BOTH empty scopes (0 and 1) and tears down their store
        // catalog subscriptions (64 - 2 + 1 = 63 on both Core and Store).
        let mut sc64 = scope(2);
        sc64.model_identity = [64u8; 32].to_vec();
        let (tx64, _rx64) = mpsc::channel(8);
        let sid64 = live
            .core
            .open(
                peer_with_pid(&live.core, std::process::id()),
                v2::OpenSession {
                    manager_incarnation: live.core.incarnation,
                    instance_id: [64u8; 16].to_vec(),
                    scope: Some(sc64),
                    process_nonce: [164u8; 16].to_vec(),
                    export_slots: 2,
                    claim_slots: 2,
                    rank_secret: SECRET.to_vec(),
                    ..Default::default()
                },
                tx64,
            )
            .expect("evicting empty scopes 0 and 1 admits 65th scope");
        assert_eq!(live.core.scopes.len(), 63);
        assert_eq!(live.core.catalogs.len(), 63);
        assert_eq!(
            store_catalog_count(&live.core),
            63,
            "Store must actually drop unwatched catalog senders on eviction"
        );
        assert!(!live.core.scopes.contains_key(&id0));
        assert!(!live.core.catalogs.contains(&id0));

        // Reopen evicted scope 0 cleanly and verify Store re-subscribes once (63 -> 64).
        live.core.session_lost(sid64);
        let (tx_reopen, _rx_reopen) = mpsc::channel(8);
        let sid_reopen = live
            .core
            .open(
                peer_with_pid(&live.core, std::process::id()),
                v2::OpenSession {
                    manager_incarnation: live.core.incarnation,
                    instance_id: [200u8; 16].to_vec(),
                    scope: Some(sc0),
                    process_nonce: [200u8; 16].to_vec(),
                    export_slots: 2,
                    claim_slots: 2,
                    rank_secret: SECRET.to_vec(),
                    ..Default::default()
                },
                tx_reopen,
            )
            .expect("reopening evicted scope 0 succeeds cleanly");
        assert!(live.core.sessions.contains_key(&sid_reopen));
        assert_eq!(live.core.scopes.len(), 64);
        assert_eq!(live.core.catalogs.len(), 64);
        assert_eq!(store_catalog_count(&live.core), 64);
        assert!(live.core.catalogs.contains(&id0));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn scope_cap_refuses_when_all_64_closed_scopes_have_index_entries() {
        let (config, shm_dir, shm_lock) = store_test_config("scope-cap-indexed");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let mut live = StoreBackedCore::start(config);

        for i in 0..64u8 {
            let mut sc = scope(2);
            sc.model_identity = [i.wrapping_add(1); 32].to_vec();
            let (tx, _rx) = mpsc::channel(8);
            let sid = live
                .core
                .open(
                    peer_with_pid(&live.core, std::process::id()),
                    v2::OpenSession {
                        manager_incarnation: live.core.incarnation,
                        instance_id: [i; 16].to_vec(),
                        scope: Some(sc),
                        process_nonce: [i.wrapping_add(50); 16].to_vec(),
                        export_slots: 2,
                        claim_slots: 2,
                        rank_secret: SECRET.to_vec(),
                        ..Default::default()
                    },
                    tx,
                )
                .expect("scope within MAX_SCOPES opens");
            let scope_id = live.core.sessions[&sid].scope;
            live.core.catalog_event(
                scope_id,
                crate::proto::CatalogEvent::Added(crate::store::EntryData {
                    key: flare_selene::PrefixKey {
                        consumed_tokens: 64,
                        digest: [i; 16],
                    },
                    parent: None,
                    bucket: [i; 16],
                    tail_pages: 1,
                    row: true,
                    tier: 0,
                    durable: false,
                    bytes: 4096,
                    packed: false,
                    required_profiles: Vec::new(),
                }),
            );
            live.core.session_lost(sid);
        }
        assert_eq!(live.core.scopes.len(), 64);

        let mut sc65 = scope(2);
        sc65.model_identity = [0xff; 32].to_vec();
        let (tx65, mut rx65) = mpsc::channel(8);
        let sid65 = live.core.open(
            peer_with_pid(&live.core, std::process::id()),
            v2::OpenSession {
                manager_incarnation: live.core.incarnation,
                instance_id: [0xff; 16].to_vec(),
                scope: Some(sc65),
                process_nonce: [0xfe; 16].to_vec(),
                export_slots: 2,
                claim_slots: 2,
                rank_secret: SECRET.to_vec(),
                ..Default::default()
            },
            tx65,
        );
        assert!(sid65.is_none(), "65th scope must be refused when all 64 retain index entries");
        let Some(v2::server_message::M::Opened(opened)) = rx65.try_recv().unwrap().m else {
            panic!("expected SessionOpened refusal");
        };
        assert_eq!(opened.status, v2::OpenStatus::InvalidScope as i32);
        assert_eq!(live.core.scopes.len(), 64);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unrelated_non_shm_peer_exit_never_drops_live_shm_holder() {
        // Scenario 1 (PID-0): foreign-UID child A connects non-shm with `(INSTANCE, nonce)`
        // first, then legitimate same-UID child B connects shm with the same `(INSTANCE, nonce)`.
        // Killing child A must NOT mark B's Proc exited, drop B's store link, or lose B's
        // restart hold across a manager crash.
        {
            let (config, shm_dir, shm_lock) = store_test_config("watch-bind-pid0");
            let _cleanup = ShmCleanup(shm_dir, shm_lock);
            let mut foreign_child = Sleeper::spawn();
            let legit_child = Sleeper::spawn();
            let shared_nonce = [0xa1; 16];
            {
                let mut live = StoreBackedCore::start(config.clone());
                let foreign_peer = OpenPeer {
                    unix: true,
                    uid: live.core.euid.wrapping_add(1),
                    gid: live.core.egid,
                    pid: 0,
                    pidfd: Some(std::sync::Arc::new(
                        crate::local::watch_pid(foreign_child.pid())
                            .0
                            .expect("pidfd"),
                    )),
                };
                let sid_foreign = open_rank0(&mut live.core, 2, shared_nonce, foreign_peer);
                assert!(!live.core.sessions[&sid_foreign].shm);
                assert!(
                    !live.core.procs[&(INSTANCE, shared_nonce)].is_watched(),
                    "non-shm peer must not install a shared-memory exit watch"
                );

                let legit_peer = peer_pid_zero_for_child(&live.core, legit_child.pid());
                let sid_legit = open_rank0(&mut live.core, 2, shared_nonce, legit_peer);
                assert!(live.core.sessions[&sid_legit].shm);
                assert!(live.core.procs[&(INSTANCE, shared_nonce)].is_watched());

                // Kill the unrelated foreign child and poll exits.
                foreign_child.kill();
                for _ in 0..20 {
                    live.core.tick();
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                let proc = &live.core.procs[&(INSTANCE, shared_nonce)];
                assert!(!proc.exited, "foreign child exit must not mark live shm holder exited");
                assert!(
                    proc.link.is_some_and(|l| l.holder_recorded),
                    "foreign child exit must not drop live shm holder store link"
                );
                live.crash();
            }
            // Restarted manager must STILL hold regions for the live legit child.
            let restarted = StoreBackedCore::start(config);
            assert!(
                restarted.held.load(std::sync::atomic::Ordering::Acquire),
                "live PID-0 holder must remain held after restart despite foreign peer exit"
            );
        }

        // Scenario 2 (visible PID): foreign-UID child A opens non-shm with `(INSTANCE, nonce)`,
        // then legit child B opens shm with `(INSTANCE, nonce)`. Killing child A must NOT drop
        // B's holder; a third same-UID child C attempting to reuse `(INSTANCE, nonce)` is refused
        // terminally (`InvalidScope`) without disturbing B.
        {
            let (config, shm_dir, shm_lock) = store_test_config("watch-bind-vis");
            let _cleanup = ShmCleanup(shm_dir, shm_lock);
            let mut foreign_child = Sleeper::spawn();
            let legit_child = Sleeper::spawn();
            let intruder_child = Sleeper::spawn();
            let shared_nonce = [0xa2; 16];
            {
                let mut live = StoreBackedCore::start(config.clone());
                let foreign_peer = OpenPeer {
                    unix: true,
                    uid: live.core.euid.wrapping_add(1),
                    gid: live.core.egid,
                    pid: foreign_child.pid(),
                    pidfd: Some(std::sync::Arc::new(
                        crate::local::watch_pid(foreign_child.pid())
                            .0
                            .expect("pidfd"),
                    )),
                };
                let sid_foreign = open_rank0(&mut live.core, 2, shared_nonce, foreign_peer);
                assert!(!live.core.sessions[&sid_foreign].shm);

                let legit_peer = peer_with_pid(&live.core, legit_child.pid());
                let sid_legit = open_rank0(&mut live.core, 2, shared_nonce, legit_peer);
                assert!(live.core.sessions[&sid_legit].shm);
                assert_eq!(
                    live.core.procs[&(INSTANCE, shared_nonce)].pid,
                    Some(legit_child.pid())
                );

                // Kill foreign child and verify legit child's watch and holder survive.
                foreign_child.kill();
                for _ in 0..20 {
                    live.core.tick();
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                let proc = &live.core.procs[&(INSTANCE, shared_nonce)];
                assert!(!proc.exited);
                assert_eq!(proc.pid, Some(legit_child.pid()));
                assert!(proc.link.is_some_and(|l| l.holder_recorded));

                // Different same-UID process reusing `(INSTANCE, shared_nonce)` is refused terminally.
                let intruder_peer = peer_with_pid(&live.core, intruder_child.pid());
                let (tx_int, mut rx_int) = mpsc::channel(8);
                let sid_int = live.core.open(
                    intruder_peer,
                    v2::OpenSession {
                        manager_incarnation: live.core.incarnation,
                        instance_id: INSTANCE.to_vec(),
                        scope: Some(scope(2)),
                        process_nonce: shared_nonce.to_vec(),
                        export_slots: 2,
                        claim_slots: 2,
                        rank_secret: SECRET.to_vec(),
                        ..Default::default()
                    },
                    tx_int,
                );
                assert!(sid_int.is_none());
                let Some(v2::server_message::M::Opened(opened)) = rx_int.try_recv().unwrap().m
                else {
                    panic!("expected SessionOpened refusal");
                };
                assert_eq!(opened.status, v2::OpenStatus::InvalidScope as i32);
                assert_eq!(live.core.instances[&INSTANCE].current, Some(sid_legit));
                live.crash();
            }
            let restarted = StoreBackedCore::start(config);
            assert!(
                restarted.held.load(std::sync::atomic::Ordering::Acquire),
                "live visible-PID holder must remain held after restart"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn distinct_pid_zero_shm_processes_are_refused_without_dropping_incumbent_holder() {
            let (config, shm_dir, shm_lock) = store_test_config("pid0-shm-conflict");
            let _cleanup = ShmCleanup(shm_dir, shm_lock);
            let legit_r0 = Sleeper::spawn();
            let mut intruder_r0 = Sleeper::spawn();
            let legit_r1 = Sleeper::spawn();
            let mut intruder_r1 = Sleeper::spawn();
            let r0_nonce = [0xb1; 16];
            let r1_nonce = [0xb2; 16];

            let has_pidfs = {
                let f1 = std::sync::Arc::new(crate::local::watch_pid(legit_r0.pid()).0.expect("pidfd"));
                let f2 = std::sync::Arc::new(crate::local::watch_pid(legit_r0.pid()).0.expect("pidfd"));
                crate::pool::core::pidfd_same_process(&f1, &f2) == Some(true)
            };
            {
                let mut live = StoreBackedCore::start(config.clone());
                let open_r0 = |core: &mut Core, peer: OpenPeer| {
                    let (tx, rx) = mpsc::channel(8);
                    let sid = core.open(
                        peer,
                        v2::OpenSession {
                            manager_incarnation: core.incarnation,
                            instance_id: INSTANCE.to_vec(),
                            scope: Some(scope(2)),
                            process_nonce: r0_nonce.to_vec(),
                            export_slots: 2,
                            claim_slots: 2,
                            rank_secret: SECRET.to_vec(),
                            ..Default::default()
                        },
                        tx,
                    );
                    (sid, rx)
                };
                let initial_peer = peer_pid_zero_for_child(&live.core, legit_r0.pid());
                let (sid_a, _) = open_r0(&mut live.core, initial_peer);
                let sid_a = sid_a.expect("initial PID-zero rank zero opens");
                assert!(live.core.sessions[&sid_a].shm);

                let reconnect_peer = peer_pid_zero_for_child(&live.core, legit_r0.pid());
                let (sid_reconnect, _) = open_r0(&mut live.core, reconnect_peer);
                let sid_live = if has_pidfs {
                    sid_reconnect.expect("pidfs proves same-process reattachment")
                } else {
                    assert!(sid_reconnect.is_none());
                    sid_a
                };

                let intruder_peer = peer_pid_zero_for_child(&live.core, intruder_r0.pid());
                let (sid_intruder, mut rx_intruder) = open_r0(&mut live.core, intruder_peer);
                assert!(sid_intruder.is_none());
                let Some(v2::server_message::M::Opened(opened)) = rx_intruder.try_recv().unwrap().m else {
                    panic!("expected SessionOpened refusal");
                };
                assert_eq!(opened.status, v2::OpenStatus::InvalidScope as i32);
                assert_eq!(live.core.instances[&INSTANCE].current, Some(sid_live));

                let mut a1 = attach(1, 0xb2);
                a1.rank0_nonce = r0_nonce.to_vec();
                let rank1_peer = peer_pid_zero_for_child(&live.core, legit_r1.pid());
                let (aid1, got1) = join(&mut live.core, a1.clone(), rank1_peer);
                let aid1 = aid1.expect("initial PID-zero rank attaches");
                assert_eq!(status(&got1), S::RankOk);
                let rank1_reconnect = peer_pid_zero_for_child(&live.core, legit_r1.pid());
                let (aid_re, _got_re) = join(&mut live.core, a1.clone(), rank1_reconnect);
                let aid_live = if has_pidfs {
                    aid_re.expect("pidfs proves same-process rank reattachment")
                } else {
                    assert!(aid_re.is_none());
                    aid1
                };
                let rank1_intruder = peer_pid_zero_for_child(&live.core, intruder_r1.pid());
                let (aid_intruder, got_intruder) = join(&mut live.core, a1, rank1_intruder);
                assert!(aid_intruder.is_none());
                assert_eq!(status(&got_intruder), S::RankBadRank);
                assert!(!live.core.agents[&aid_live].drain_only);

                live.core.force_pre_pidfs = true;
                let fb_inst = [0xb9; 16];
                let fb_r0_nonce = [0xb3; 16];
                let fb_first = Sleeper::spawn();
                let fb_second = Sleeper::spawn();
                let open_fb = |core: &mut Core, peer: OpenPeer| {
                    let (tx, rx) = mpsc::channel(8);
                    let sid = core.open(
                        peer,
                        v2::OpenSession {
                            manager_incarnation: core.incarnation,
                            instance_id: fb_inst.to_vec(),
                            scope: Some(scope(2)),
                            process_nonce: fb_r0_nonce.to_vec(),
                            export_slots: 2,
                            claim_slots: 2,
                            rank_secret: SECRET.to_vec(),
                            ..Default::default()
                        },
                        tx,
                    );
                    (sid, rx)
                };
                let fb_initial = peer_pid_zero_for_child(&live.core, fb_first.pid());
                let (sid_fb1, _) = open_fb(&mut live.core, fb_initial);
                let sid_fb1 = sid_fb1.expect("initial fallback session opens");
                for child in [&fb_first, &fb_second] {
                    let refused_peer = peer_pid_zero_for_child(&live.core, child.pid());
                    let (sid_refused, mut rx_refused) = open_fb(&mut live.core, refused_peer);
                    assert!(sid_refused.is_none());
                    let Some(v2::server_message::M::Opened(opened)) = rx_refused.try_recv().unwrap().m else {
                        panic!("expected fallback SessionOpened refusal");
                    };
                    assert_eq!(opened.status, v2::OpenStatus::InvalidScope as i32);
                    assert_eq!(live.core.instances[&fb_inst].current, Some(sid_fb1));
                }

                let mut fb_attach = attach(1, 0xb4);
                fb_attach.instance_id = fb_inst.to_vec();
                fb_attach.rank0_nonce = fb_r0_nonce.to_vec();
                let fb_rank_peer = peer_pid_zero_for_child(&live.core, fb_second.pid());
                let (fb_aid, got0) = join(&mut live.core, fb_attach.clone(), fb_rank_peer);
                let fb_aid = fb_aid.expect("initial fallback rank attaches");
                assert_eq!(status(&got0), S::RankOk);
                let fb_rank_refused = peer_pid_zero_for_child(&live.core, fb_second.pid());
                let (aid_refused, got_refused) = join(&mut live.core, fb_attach, fb_rank_refused);
                assert!(aid_refused.is_none());
                assert_eq!(status(&got_refused), S::RankBadRank);
                assert!(!live.core.agents[&fb_aid].drain_only);
                live.core.force_pre_pidfs = false;

                intruder_r0.kill();
                intruder_r1.kill();
                for _ in 0..20 {
                    live.core.tick();
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                for nonce in [r0_nonce, r1_nonce] {
                    let proc = &live.core.procs[&(INSTANCE, nonce)];
                    assert!(!proc.exited);
                    assert!(proc.link.is_some_and(|link| link.holder_recorded));
                }
                live.crash();
            }

            let restarted = StoreBackedCore::start(config);
            assert!(
                restarted.held.load(std::sync::atomic::Ordering::Acquire),
                "live PID-zero holders remain held after refused reattachments and restart"
            );
        }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn distinct_visible_channel_rank_with_same_nonce_cannot_clear_live_visible_holder() {
        let (config, shm_dir, shm_lock) = store_test_config("vis-nonce-spoof");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let r0_proc = Sleeper::spawn();
        let holder_agent = Sleeper::spawn();
        let other_agent = Sleeper::spawn();

        {
            let mut first = StoreBackedCore::start(config.clone());
            let p_r0 = peer_with_pid(&first.core, r0_proc.pid());
            open_rank0(&mut first.core, 2, RANK0, p_r0);
            let p_holder = peer_with_pid(&first.core, holder_agent.pid());
            let (aid, got) = join(&mut first.core, attach(1, 0x6c), p_holder);
            assert!(aid.is_some());
            assert_eq!(status(&got), S::RankOk);
            // Kill rank 0 so only the visible-PID rank 1 holder remains across restart.
            drop(r0_proc);
            first.crash();
        }

        let mut second = StoreBackedCore::start(config);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (hub, _chan_events) = crate::data::channel::Hub::start(
            &tokio::runtime::Handle::current(),
            listener,
            std::sync::Arc::new(crate::regions::LocalRegions::new(
                Arena::new(1 << 20).unwrap(),
                Arena::new(1 << 20).unwrap(),
            )),
            None,
            64,
            None,
        )
        .unwrap();
        second.core.cfg.channel = Some(hub);
        assert!(second.held.load(std::sync::atomic::Ordering::Acquire));

        let sid_tcp = open_rank0(&mut second.core, 2, [0x7d; 16], tcp());
        assert!(!second.core.sessions[&sid_tcp].shm);

        // Different OS process (`other_agent`) presenting `holder_agent`'s nonce in channel mode
        // MUST NOT clear `holder_agent`'s same-namespace visible-PID restart hold.
        let mut spoof = attach(1, 0x6c);
        spoof.rank0_nonce = [0x7d; 16].to_vec();
        let p_other = peer_with_pid(&second.core, other_agent.pid());
        let (aid_other, got_other) = join(&mut second.core, spoof.clone(), p_other);
        assert!(aid_other.is_some());
        assert_eq!(status(&got_other), S::RankOk);
        assert!(
            second.held.load(std::sync::atomic::Ordering::Acquire),
            "different PID with matching nonce must not settle live same-namespace visible holder"
        );

        // Control: the actual `holder_agent` PID reattaching DOES settle the hold.
        let p_real = peer_with_pid(&second.core, holder_agent.pid());
        let (aid_real, got_real) = join(&mut second.core, spoof, p_real);
        assert!(aid_real.is_some());
        assert_eq!(status(&got_real), S::RankOk);
        assert!(
            !second.held.load(std::sync::atomic::Ordering::Acquire),
            "actual visible holder PID reattaching must settle the hold"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn visible_pid_channel_rank_settles_prior_pid_zero_hold() {
        let (config, shm_dir, shm_lock) = store_test_config("reverse-vis-settle");
        let _cleanup = ShmCleanup(shm_dir, shm_lock);
        let r0_proc = Sleeper::spawn();
        let agent_proc = Sleeper::spawn();
        let agent_nonce = [0x6b; 16];

        // First run: rank 1 attaches as a PID-0 shared-memory holder (only its nonce is stored).
        {
            let mut first = StoreBackedCore::start(config.clone());
            let p0 = peer_with_pid(&first.core, r0_proc.pid());
            open_rank0(&mut first.core, 2, RANK0, p0);
            let p1 = peer_pid_zero_for_child(&first.core, agent_proc.pid());
            let (aid, got) = join(&mut first.core, attach(1, 0x6b), p1);
            assert!(aid.is_some());
            assert_eq!(status(&got), S::RankOk);
            drop(r0_proc);
            let holders = format!("0 {:032x}\n", u128::from_le_bytes(agent_nonce));
            std::fs::write(first.shm_dir.join("holders"), holders).unwrap();
            first.crash();
        }

        // Second run: rank 0 opens over TCP (channel mode), then rank 1 reattaches with a
        // VISIBLE PID (`peer.pid != 0`) over Unix in channel mode (`shm == false`, `shm_capable == true`).
        let mut second = StoreBackedCore::start(config);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (hub, _chan_events) = crate::data::channel::Hub::start(
            &tokio::runtime::Handle::current(),
            listener,
            std::sync::Arc::new(crate::regions::LocalRegions::new(
                Arena::new(1 << 20).unwrap(),
                Arena::new(1 << 20).unwrap(),
            )),
            None,
            64,
            None,
        )
        .unwrap();
        second.core.cfg.channel = Some(hub);
        assert!(second.held.load(std::sync::atomic::Ordering::Acquire), "prior pid_zero hold must be active");
        let sid_tcp = open_rank0(&mut second.core, 2, [0x7c; 16], tcp());
        assert!(!second.core.sessions[&sid_tcp].shm);

        let p1_vis = peer_with_pid(&second.core, agent_proc.pid());
        let mut a = attach(1, 0x6b);
        a.rank0_nonce = [0x7c; 16].to_vec();
        let (aid2, got2) = join(&mut second.core, a, p1_vis);
        assert!(aid2.is_some());
        assert_eq!(status(&got2), S::RankOk);
        assert!(
            !second.held.load(std::sync::atomic::Ordering::Acquire),
            "visible-PID channel-only rank reattach must settle its prior pid_zero hold"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn mismatched_uid_or_gid_open_cannot_settle_prior_shm_hold() {
        let pidfd_for = |pid: u32| {
            Some(std::sync::Arc::new(
                crate::local::watch_pid(pid).0.expect("pidfd_open supported"),
            ))
        };
        let is_held = |core: &Core| -> bool {
            let (tx, rx) = tokio::sync::oneshot::channel();
            core.store_send(crate::store::StoreCommand::HeldForPreviousRun { reply: tx });
            tokio::task::block_in_place(|| rx.blocking_recv().expect("held reply"))
        };

        // Scenario A: single pid_zero holder ONLY so `is_held` uniquely discriminates it.
        {
            let (config, shm_dir, shm_lock) = store_test_config("uid-mismatch-p0");
            let _cleanup = ShmCleanup(shm_dir, shm_lock);
            let holder_nonce = [0x91; 16];
            let legit_child = Sleeper::spawn();
            let mut foreign_child = Sleeper::spawn();
            {
                let mut first = StoreBackedCore::start(config.clone());
                let mut p_zero = peer_with_pid(&first.core, 0);
                p_zero.pidfd = pidfd_for(legit_child.pid());
                let sid0 = open_rank0(&mut first.core, 2, holder_nonce, p_zero);
                assert!(first.core.sessions[&sid0].shm);
            }
            let mut second = StoreBackedCore::start(config);
            assert!(is_held(&second.core), "pid_zero prior hold must be active");

            // Foreign-UID Unix peer (independent OS process, pid=0, pidfd=Some, matching nonce)
            // opens non-shm and MUST NOT clear the sole pid_zero restart hold.
            let foreign_pid_zero = OpenPeer {
                unix: true,
                uid: second.core.euid.wrapping_add(1),
                gid: second.core.egid,
                pid: 0,
                pidfd: pidfd_for(foreign_child.pid()),
            };
            let (tx1, _rx1) = mpsc::channel(8);
            let sid1 = second
                .core
                .open(
                    foreign_pid_zero,
                    v2::OpenSession {
                        manager_incarnation: second.core.incarnation,
                        instance_id: INSTANCE.to_vec(),
                        scope: Some(scope(2)),
                        process_nonce: holder_nonce.to_vec(),
                        export_slots: 2,
                        claim_slots: 2,
                        rank_secret: SECRET.to_vec(),
                        ..Default::default()
                    },
                    tx1,
                )
                .expect("foreign-UID Unix peer opens in non-shm mode");
            assert!(!second.core.sessions[&sid1].shm);
            assert!(
                is_held(&second.core),
                "mismatched-UID Unix peer must NOT clear sole pid_zero prior hold"
            );

            // Control: same-UID/GID peer (live legit_child) settles the hold, and killing
            // foreign_child afterwards must NOT drop legit_child's watched holder.
            let mut legit = peer_with_pid(&second.core, 0);
            legit.pidfd = pidfd_for(legit_child.pid());
            let sid_ok = open_rank0(&mut second.core, 2, holder_nonce, legit);
            assert!(second.core.sessions[&sid_ok].shm);
            assert!(
                !is_held(&second.core),
                "same-UID/GID peer reconnect must settle the sole pid_zero hold"
            );
            foreign_child.kill();
            for _ in 0..20 {
                second.core.tick();
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(!second.core.procs[&(INSTANCE, holder_nonce)].exited);
            assert!(
                second.core.procs[&(INSTANCE, holder_nonce)]
                    .link
                    .is_some_and(|l| l.holder_recorded)
            );
        }

        // Scenario B: single visible-PID holder ONLY so `is_held` uniquely discriminates it.
        {
            let (config, shm_dir, shm_lock) = store_test_config("gid-mismatch-vis");
            let _cleanup = ShmCleanup(shm_dir, shm_lock);
            let holder_proc = Sleeper::spawn();
            {
                let mut first = StoreBackedCore::start(config.clone());
                let p_vis = peer_with_pid(&first.core, holder_proc.pid());
                let sid_vis = open_rank0(&mut first.core, 2, [0x92; 16], p_vis);
                assert!(first.core.sessions[&sid_vis].shm);
            }
            let mut second = StoreBackedCore::start(config);
            assert!(is_held(&second.core), "visible-PID prior hold must be active");

            // Foreign-GID Unix peer with the holder's PID MUST NOT clear the sole visible-PID hold.
            let foreign_vis = OpenPeer {
                unix: true,
                uid: second.core.euid,
                gid: second.core.egid.wrapping_add(1),
                pid: holder_proc.pid(),
                pidfd: pidfd_for(holder_proc.pid()),
            };
            let (tx2, _rx2) = mpsc::channel(8);
            let sid2 = second
                .core
                .open(
                    foreign_vis,
                    v2::OpenSession {
                        manager_incarnation: second.core.incarnation,
                        instance_id: [0x93; 16].to_vec(),
                        scope: Some(scope(2)),
                        process_nonce: [0x93; 16].to_vec(),
                        export_slots: 2,
                        claim_slots: 2,
                        rank_secret: SECRET.to_vec(),
                        ..Default::default()
                    },
                    tx2,
                )
                .expect("foreign-GID Unix peer opens in non-shm mode");
            assert!(!second.core.sessions[&sid2].shm);
            assert!(
                is_held(&second.core),
                "mismatched-GID Unix peer must NOT clear sole visible-PID prior hold"
            );

            // Control: same-UID/GID peer with that PID DOES settle the hold.
            let legit = peer_with_pid(&second.core, holder_proc.pid());
            let sid_ok = open_rank0(&mut second.core, 2, [0x94; 16], legit);
            assert!(second.core.sessions[&sid_ok].shm);
            assert!(
                !is_held(&second.core),
                "same-UID/GID peer reconnect must settle the sole visible-PID hold"
            );
        }
    }
}
