/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */


    use super::*;
use std::net::TcpListener;
    use crate::testing::{StoppedCopier, geometry};
    use std::time::{SystemTime, UNIX_EPOCH};

    pub(super) fn directory(test: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("flare-shard-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    /// A staged transport without a staging pool: its disk thread runs truncates and unlinks.
    fn staged() -> Staged {
        let transfers = StoppedCopier::shared(&[geometry(64, &[("kv", 4096)], 4096)]).unwrap();
        Staged::new(
            None,
            transfers,
            DiskThread::start("flare-shard-test").unwrap(),
        )
    }

    pub(super) fn connected() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (client, listener.accept().unwrap().0)
    }

    fn record_file(directory: &Path, tokens: u64) -> PathBuf {
        let path = directory.join(record::file_name(&key(tokens, 0x5a)));
        std::fs::write(&path, vec![1u8; 8192]).unwrap();
        path
    }

    /// Poll until `count` events arrived, failing after a few seconds.
    fn events(transport: &mut Sharded, count: usize) -> Vec<TransportEvent> {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut events = Vec::new();
        while events.len() < count {
            assert!(Instant::now() < deadline, "only {events:?} arrived");
            transport.poll(&mut events).unwrap();
            std::thread::sleep(IDLE);
        }
        events
    }

    /// Poll for a while and require that nothing was reported.
    fn quiet(transport: &mut Sharded) {
        let mut events = Vec::new();
        for _ in 0..50 {
            transport.poll(&mut events).unwrap();
            std::thread::sleep(IDLE);
        }
        assert!(events.is_empty(), "{events:?}");
    }

    fn reply(peer: &mut Link) -> (u8, Vec<u8>) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(frame) = peer.receive().unwrap() {
                return frame;
            }
            assert!(Instant::now() < deadline, "no frame arrived");
            std::thread::sleep(IDLE);
        }
    }

    #[test]
    fn rank_zero_reports_a_job_after_every_rank_and_unlinks_partial_stores() {
        let directory = directory("zero");
        let (zero, peer) = connected();
        let mut peer = Link::new(peer).unwrap();
        let mut transport = Sharded::new(staged(), vec![Link::new(zero).unwrap()]).unwrap();

        // Rank zero's unlink finishes first; the job waits for the peer.
        let first = record_file(&directory, 128);
        transport.unlink(JobId(1), first.clone()).unwrap();
        let (tag, payload) = reply(&mut peer);
        let mut reader = Reader(&payload);
        assert_eq!((tag, reader.u64().unwrap()), (UNLINK, 1));
        assert_eq!(reader.text().unwrap(), name(&first).unwrap());
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut pending = Vec::new();
        while first.exists() {
            assert!(
                Instant::now() < deadline,
                "rank zero never unlinked {}",
                first.display()
            );
            transport.poll(&mut pending).unwrap();
            assert!(pending.is_empty(), "{pending:?}");
            std::thread::sleep(IDLE);
        }
        quiet(&mut transport);
        assert!(!first.exists());
        peer.send(&encode_event(Kind::Unlinked, JobId(1), &Ok(0)))
            .unwrap();
        assert!(matches!(
            events(&mut transport, 1).as_slice(),
            [TransportEvent::Unlinked {
                id: JobId(1),
                result: Ok(())
            }]
        ));

        // A peer's failure fails the job and names the rank.
        let second = record_file(&directory, 256);
        transport.truncate(JobId(2), second.clone(), 4096).unwrap();
        assert_eq!(reply(&mut peer).0, TRUNCATE);
        peer.send(&encode_event(
            Kind::Truncated,
            JobId(2),
            &Err(invalid("disk full")),
        ))
        .unwrap();
        match events(&mut transport, 1).as_slice() {
            [
                TransportEvent::Truncated {
                    id: JobId(2),
                    result: Err(error),
                },
            ] => {
                assert!(error.to_string().contains("rank 1: "), "{error}");
                assert!(error.to_string().contains("disk full"), "{error}");
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(std::fs::metadata(&second).unwrap().len(), 4096);

        // Rank zero wrote a record the peer failed to write: rank zero removes its file and
        // only then reports the store as failed. The peer, which wrote nothing, is not asked.
        let third = record_file(&directory, 384);
        transport.pending.insert(
            (Kind::Stored, JobId(3)),
            Pending {
                kind: Kind::Stored,
                results: vec![Some(Ok(8192)), None],
                invalidated: false,
                path: Some(third.clone()),
                cleanup: None,
                max_active: Duration::ZERO,
                saw_excluded_wait: false,
                header: None,
                shard_packed: crate::shared::packed::ShardPacked::default(),
                started: Instant::now(),
            },
        );
        transport.record(
            Kind::Stored,
            JobId(3),
            1,
            Err(invalid("no space")),
            Default::default(),
            Duration::ZERO,
        );
        match events(&mut transport, 1).as_slice() {
            [
                TransportEvent::StoreInvalidated {
                    id: JobId(3),
                    error,
                },
            ] => {
                assert!(error.to_string().contains("no space"), "{error}");
            }
            other => panic!("{other:?}"),
        }
        assert!(!third.exists());

        // The peer wrote a record rank zero failed to write: the peer is asked to remove it,
        // with a job id outside the disk store's, and the failure waits for its answer.
        let fourth = record_file(&directory, 512);
        transport.pending.insert(
            (Kind::Stored, JobId(4)),
            Pending {
                kind: Kind::Stored,
                results: vec![Some(Err(invalid("short write"))), None],
                invalidated: false,
                path: Some(fourth.clone()),
                cleanup: None,
                max_active: Duration::ZERO,
                saw_excluded_wait: false,
                header: None,
                shard_packed: crate::shared::packed::ShardPacked::default(),
                started: Instant::now(),
            },
        );
        transport.record(Kind::Stored, JobId(4), 1, Ok(8192), Default::default(), Duration::ZERO);
        let (tag, payload) = reply(&mut peer);
        let mut reader = Reader(&payload);
        let internal = reader.u64().unwrap();
        assert_eq!(tag, UNLINK);
        assert!(internal >= INTERNAL_JOBS);
        assert_eq!(reader.text().unwrap(), name(&fourth).unwrap());
        quiet(&mut transport);
        peer.send(&encode_event(Kind::Unlinked, JobId(internal), &Ok(0)))
            .unwrap();
        match events(&mut transport, 1).as_slice() {
            [
                TransportEvent::StoreInvalidated {
                    id: JobId(4),
                    error,
                },
            ] => {
                assert!(error.to_string().contains("short write"), "{error}");
            }
            other => panic!("{other:?}"),
        }

        // A cleanup unlink that itself fails leaves a file the index does not
        // charge for, so the failure names the rank that kept it.
        let sixth = record_file(&directory, 576);
        transport.pending.insert(
            (Kind::Stored, JobId(6)),
            Pending {
                kind: Kind::Stored,
                results: vec![Some(Err(invalid("no space"))), None],
                invalidated: false,
                path: Some(sixth.clone()),
                cleanup: None,
                max_active: Duration::ZERO,
                saw_excluded_wait: false,
                header: None,
                shard_packed: crate::shared::packed::ShardPacked::default(),
                started: Instant::now(),
            },
        );
        transport.record(Kind::Stored, JobId(6), 1, Ok(8192), Default::default(), Duration::ZERO);
        let (tag, payload) = reply(&mut peer);
        let mut reader = Reader(&payload);
        let internal = reader.u64().unwrap();
        assert_eq!(tag, UNLINK);
        peer.send(&encode_event(
            Kind::Unlinked,
            JobId(internal),
            &Err(invalid("directory is read-only")),
        ))
        .unwrap();
        match events(&mut transport, 1).as_slice() {
            [
                TransportEvent::StoreInvalidated {
                    id: JobId(6),
                    error,
                },
            ] => {
                let error = error.to_string();
                assert!(error.contains("no space"), "{error}");
                assert!(error.contains("cleanup unlink failed"), "{error}");
                assert!(error.contains("rank 1"), "{error}");
            }
            other => panic!("{other:?}"),
        }

        // When every write fails, the previous files remain usable.
        let seventh = record_file(&directory, 608);
        transport.pending.insert(
            (Kind::Stored, JobId(7)),
            Pending {
                kind: Kind::Stored,
                results: vec![Some(Err(invalid("write failed"))), None],
                invalidated: false,
                path: Some(seventh.clone()),
                cleanup: None,
                max_active: Duration::ZERO,
                saw_excluded_wait: false,
                header: None,
                shard_packed: crate::shared::packed::ShardPacked::default(),
                started: Instant::now(),
            },
        );
        transport.record(
            Kind::Stored,
            JobId(7),
            1,
            Err(invalid("disk full")),
            Default::default(),
            Duration::ZERO,
        );
        assert!(matches!(
            events(&mut transport, 1).as_slice(),
            [TransportEvent::Stored {
                id: JobId(7),
                result: Err(_), ..
            }]
        ));
        assert!(seventh.exists());

        // A broken connection fails every job still waiting on that rank.
        let fifth = record_file(&directory, 640);
        transport.unlink(JobId(5), fifth).unwrap();
        assert_eq!(reply(&mut peer).0, UNLINK);
        drop(peer);
        // The peer may still be copying into the ids of the jobs it already
        // received, so the transport stops instead of reporting them failed.
        let mut reported = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        let error = loop {
            assert!(
                Instant::now() < deadline,
                "the transport never noticed the broken link"
            );
            match transport.poll(&mut reported) {
                Ok(()) => std::thread::sleep(IDLE),
                Err(error) => break error,
            }
        };
        assert!(error.to_string().contains("rank 1"), "{error}");
        assert!(reported.is_empty(), "{reported:?}");
        assert!(
            transport
                .unlink(JobId(6), record_file(&directory, 768))
                .is_err()
        );
        // A poisoned transport never confirms its drain, so its staging and
        // transfer threads stay alive with it.
        assert!(transport.close().is_err());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn peer_service_mirrors_jobs_into_its_own_directory_until_closed() {
        let zero_directory = directory("mirror-zero");
        let peer_directory = directory("mirror-peer");
        let (zero, peer) = connected();
        let lock = crate::testing::directory_lock(&peer_directory).unwrap();
        let service_directory = peer_directory.clone();
        let service = std::thread::spawn(move || {
            let mut peer = Peer {
                staged: staged(),
                directory: service_directory,
                fingerprint: [3; 16],
                geometry: vec![geometry(64, &[("kv", 4096)], 4096)],
                link: Link::new(peer).unwrap(),
                _lock: lock,
            };
            let outcome = peer.run();
            let (drained, shutdown) = peer.shutdown();
            if !drained {
                std::mem::forget(peer);
            }
            outcome.and(shutdown)
        });
        let mut transport = Sharded::new(staged(), vec![Link::new(zero).unwrap()]).unwrap();
        let (ours, theirs) = (
            record_file(&zero_directory, 128),
            record_file(&peer_directory, 128),
        );
        let (kept_ours, kept_theirs) = (
            record_file(&zero_directory, 256),
            record_file(&peer_directory, 256),
        );
        transport.unlink(JobId(1), ours.clone()).unwrap();
        transport
            .truncate(JobId(2), kept_ours.clone(), 4096)
            .unwrap();
        let capture = key(134, 0x5a);
        let header = Header::new(
            &[geometry(64, &[("kv", 4096)], 4096)],
            [7; 32],
            [2; 16],
            capture,
            Some(key(128, 0x5a)),
            [0; 16],
            0,
            SystemTime::now(),
        )
        .unwrap()
        .with_capture_role(crate::CaptureRole::Endpoint);
        let file = record::file_name(&capture);
        transport
            .store_empty(
                JobId(3),
                header.clone(),
                zero_directory.join(record::temporary_name(&capture)),
                zero_directory.join(&file),
            )
            .unwrap();
        let mut events = events(&mut transport, 3);
        events.sort_by_key(|event| Kind::of(event).1);
        assert!(matches!(
            events.as_slice(),
            [
                TransportEvent::Unlinked {
                    id: JobId(1),
                    result: Ok(())
                },
                TransportEvent::Truncated {
                    id: JobId(2),
                    result: Ok(())
                },
                TransportEvent::Stored {
                    id: JobId(3),
                    result: Ok(_),
                    ..
                },
            ]
        ));
        for (directory, fingerprint) in [(&zero_directory, [2; 16]), (&peer_directory, [3; 16])] {
            let bytes = std::fs::read(directory.join(&file)).unwrap();
            assert_eq!(bytes.len() as u64, header.length(false));
            let stored = Header::decode(&bytes).unwrap();
            assert_eq!(stored.parent, header.parent);
            assert_eq!(stored.capture_role(), crate::CaptureRole::Endpoint);
            assert_eq!(stored.fingerprint, fingerprint);
        }
        assert!(!ours.exists() && !theirs.exists());
        assert_eq!(std::fs::metadata(&kept_ours).unwrap().len(), 4096);
        assert_eq!(std::fs::metadata(&kept_theirs).unwrap().len(), 4096);

        transport.close().unwrap();
        service.join().unwrap().unwrap();
        std::fs::remove_dir_all(zero_directory).unwrap();
        std::fs::remove_dir_all(peer_directory).unwrap();
    }

    fn key(tokens: u64, seed: u8) -> PrefixKey {
        PrefixKey {
            consumed_tokens: tokens,
            digest: [seed; 16],
        }
    }

    fn scanned(key: PrefixKey, parent: Option<PrefixKey>, row: bool, fingerprint: u8) -> Scanned {
        let geometry = vec![geometry(64, &[("kv", 4096)], 4096)];
        let mut header = Header::new(
            &geometry,
            [7; 32],
            [fingerprint; 16],
            key,
            parent,
            [0; 16],
            2,
            UNIX_EPOCH + Duration::from_secs(1_000_000),
        )
        .unwrap();
        header.row_checksum = fingerprint as u64;
        Scanned {
            bytes: if row {
                header.length_with_row()
            } else {
                header.row_segment
            },
            path: PathBuf::from(record::file_name(&key)),
            header,
            row,
            modified: SystemTime::now(),
        }
    }

    #[test]
    fn an_unconfirmed_drain_is_reported_so_the_peer_keeps_its_staging() {
        let directory = directory("drain");
        let lock = crate::testing::directory_lock(&directory).unwrap();
        let (zero, peer) = connected();
        let mut peer = Peer {
            staged: staged(),
            directory,
            fingerprint: [3; 16],
            geometry: vec![geometry(64, &[("kv", 4096)], 4096)],
            link: Link::new(peer).unwrap(),
            _lock: lock,
        };
        // The link failed, so the peer cannot report that it drained. The
        // caller must retain the transport rather than release its staging
        // under copies that may still run.
        peer.link.fail(invalid("rank zero closed the connection"));
        let (drained, result) = peer.shutdown();
        assert!(drained, "staged transport drained cleanly despite broken link");
        assert!(result.is_err(), "cannot report CLOSED over broken link");
        drop(zero);
    }

    #[test]
    fn a_job_past_its_deadline_stops_the_transport() {
        let (zero, _peer) = connected();
        let mut transport = Sharded::new(staged(), vec![Link::new(zero).unwrap()]).unwrap();
        transport.pending.insert(
            (Kind::Unlinked, JobId(7)),
            Pending {
                kind: Kind::Unlinked,
                results: vec![Some(Ok(0)), None],
                invalidated: false,
                path: None,
                cleanup: None,
                max_active: Duration::ZERO,
                saw_excluded_wait: false,
                header: None,
                shard_packed: crate::shared::packed::ShardPacked::default(),
                started: Instant::now() - JOB_TIMEOUT - Duration::from_secs(1),
            },
        );
        transport.expire();
        let mut events = Vec::new();
        let error = transport.poll(&mut events).unwrap_err();
        assert!(error.to_string().contains("did not complete"), "{error}");
        assert!(events.is_empty(), "{events:?}");
    }

    #[test]
    fn a_peer_rejects_a_header_from_another_layout() {
        let directory = directory("layout");
        let lock = crate::testing::directory_lock(&directory).unwrap();
        let (zero, peer) = connected();
        let peer = Peer {
            staged: staged(),
            directory,
            fingerprint: [3; 16],
            geometry: vec![geometry(64, &[("kv", 4096)], 4096)],
            link: Link::new(peer).unwrap(),
            _lock: lock,
        };
        let own = Header::new(
            &peer.geometry,
            [7; 32],
            [1; 16],
            key(128, 0x5a),
            None,
            [0; 16],
            2,
            UNIX_EPOCH + Duration::from_secs(1_000_000),
        )
        .unwrap();
        assert!(peer.own(own).is_ok());
        let wider = vec![geometry(64, &[("kv", 8192)], 8192)];
        let foreign = Header::new(
            &wider,
            [7; 32],
            [1; 16],
            key(128, 0x5a),
            None,
            [0; 16],
            2,
            UNIX_EPOCH + Duration::from_secs(1_000_000),
        )
        .unwrap();
        assert!(peer.own(foreign).is_err());
        drop(zero);
    }

    #[test]
    fn a_peer_that_stops_reading_fails_the_job_instead_of_blocking() {
        let (zero, peer) = connected();
        let mut link = Link::new(zero).unwrap();
        // The peer never reads, so the socket buffer and then the queue fill.
        let frame = vec![0u8; 1 << 20];
        let started = Instant::now();
        let mut failure = None;
        for _ in 0..(BACKLOG * 4) {
            if let Err(error) = link.enqueue(&frame) {
                failure = Some(error);
                break;
            }
        }
        assert!(started.elapsed() < Duration::from_secs(5));
        let failure = failure.expect("the queue accepted more than its backlog");
        assert!(failure.to_string().contains("backlog"), "{failure}");
        drop(peer);
    }

    #[test]
    fn agreement_keeps_records_every_rank_holds_and_drops_their_orphans() {
        let (a, b, c, d) = (key(128, 1), key(256, 2), key(384, 3), key(128, 4));
        let zero = vec![
            scanned(a, None, true, 0),
            scanned(b, Some(a), true, 0),
            scanned(c, Some(b), true, 0),
            scanned(d, None, true, 0),
        ];
        // Rank one lacks b's row and holds no d; rank two lacks d's row too.
        let one = vec![
            scanned(a, None, true, 1),
            scanned(b, Some(a), false, 1),
            scanned(c, Some(b), true, 1),
        ];
        let two = vec![
            scanned(a, None, true, 2),
            scanned(b, Some(a), true, 2),
            scanned(c, Some(b), true, 2),
            scanned(d, None, false, 2),
        ];
        let peers = [one, two]
            .iter()
            .map(|records| decode_summary(&summary(records).unwrap()[5..]).unwrap())
            .collect::<Vec<_>>();
        let agreed = agree(&zero, &peers).unwrap();
        assert_eq!(agreed, HashMap::from([(a, true), (b, false), (c, true)]));
        let decoded = decode_agreed(&encode_agreed(&agreed)[5..]).unwrap();
        assert_eq!(decoded, agreed);

        // A peer whose header for `a` differs drops `a` and, with it, every descendant.
        let mut other = scanned(a, None, true, 1);
        other.header.bucket = [9; 16];
        let peers = [decode_summary(&summary(&[other]).unwrap()[5..]).unwrap()];
        assert!(agree(&zero, &peers).unwrap().is_empty());
    }

    #[test]
    fn agreement_compares_legacy_and_v3_headers_by_geometry() {
        for (version, replication) in [
            (1u32, record::Replication::default()),
            (2u32, record::Replication { pages: true, row: true }),
        ] {
            let mut compact = scanned(key(128, 1), None, true, 0);
            compact.header.set_replication(replication).unwrap();
            let mut bytes = compact.header.encode().unwrap();
            assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 3);
            bytes[8..12].copy_from_slice(&version.to_le_bytes());
            // This fixture has one rank and one plane. Legacy entries retain
            // an eight-byte plane size followed by the eight-byte row size.
            bytes[181..189].copy_from_slice(&compact.header.ranks[0].planes[0].to_le_bytes());
            bytes[189..197].copy_from_slice(&compact.header.ranks[0].row_bytes.to_le_bytes());
            bytes[197..].fill(0);
            let mut legacy = compact.clone();
            legacy.header = Header::decode(&bytes).unwrap();
            assert_eq!(legacy.header, compact.header);
            assert_eq!(legacy.header.encode().unwrap(), bytes);

            for (local, peer) in [(&compact, &legacy), (&legacy, &compact)] {
                let peers = [decode_summary(&summary(std::slice::from_ref(peer)).unwrap()[5..]).unwrap()];
                assert_eq!(
                    agree(std::slice::from_ref(local), &peers).unwrap(),
                    HashMap::from([(local.header.key, true)]),
                );
            }

            let mut different = legacy;
            different.header.ranks[0].row_bytes += 4096;
            let peers = [decode_summary(&summary(&[different]).unwrap()[5..]).unwrap()];
            assert!(agree(&[compact], &peers).unwrap().is_empty());
        }
    }

    #[test]
    fn events_and_peer_file_names_round_trip_and_reject_paths() {
        let event = TransportEvent::StoreInvalidated {
            id: JobId(11),
            error: invalid("partial store"),
        };
        let (kind, id, result, excluded_wait) = Kind::of(&event);
        let frame = encode_event_with_wait(kind, id, &result, excluded_wait);
        let (kind, id, result, decoded_wait) = decode_event_with_wait(&frame[5..]).unwrap();
        assert_eq!(decoded_wait, Duration::ZERO);
        assert!(matches!(
            kind.event(id, result, decoded_wait),
            TransportEvent::StoreInvalidated { id: JobId(11), .. }
        ));
        let fetched_frame = encode_event_with_wait(
            Kind::Fetched,
            JobId(12),
            &Ok(4096),
            Duration::from_millis(123),
        );
        let (fkind, fid, fresult, fwait) = decode_event_with_wait(&fetched_frame[5..]).unwrap();
        assert_eq!((fkind, fid, fresult.unwrap(), fwait), (Kind::Fetched, JobId(12), 4096, Duration::from_millis(123)));
        for result in [
            Ok(42u64),
            Err(invalid("disk full")),
            Err(Error::caused_by(
                "rank 1: page checksum mismatch",
                invalid("page checksum mismatch").with_record_read(),
            )),
        ] {
            let frame = encode_event(Kind::Fetched, JobId(9), &result);
            let (kind, id, decoded) = decode_event(&frame[5..]).unwrap();
            assert_eq!((kind, id), (Kind::Fetched, JobId(9)));
            match (result, decoded) {
                (Ok(a), Ok(b)) => assert_eq!(a, b),
                (Err(a), Err(b)) => {
                    assert!(b.to_string().contains(&a.to_string()));
                    assert_eq!(a.is_record_read(), b.is_record_read());
                }
                other => panic!("{other:?}"),
            }
        }
        let directory = Path::new("/records");
        let key = key(4096, 0xab);
        let plain = record::file_name(&key);
        assert_eq!(file(directory, &plain).unwrap(), directory.join(&plain));
        let temporary = record::temporary_name(&key);
        assert_eq!(
            file(directory, &temporary).unwrap(),
            directory.join(&temporary)
        );
        for name in [
            "../etc/passwd",
            "/abs.ckpt",
            "x.ckpt",
            ".tmp",
            "",
            &format!("a/{plain}"),
        ] {
            assert!(file(directory, name).is_err(), "{name:?}");
        }
    }

#[test]
fn record_read_failure_survives_rank_events_and_aggregation() {
    let results = [
        Err(invalid("copy cancelled")),
        Err(invalid("page checksum mismatch").with_record_read()),
    ]
    .into_iter()
    .map(|result| {
        let frame = encode_event(Kind::Fetched, JobId(9), &result);
        let (kind, id, result) = decode_event(&frame[5..]).unwrap();
        assert_eq!((kind, id), (Kind::Fetched, JobId(9)));
        Some(result)
    })
    .collect();
    let mut transport = Sharded::new(staged(), Vec::new()).unwrap();
    transport.finish(
        JobId(9),
        Pending {
            kind: Kind::Fetched,
            results,
            invalidated: false,
            path: None,
            cleanup: None,
            max_active: Duration::ZERO,
            saw_excluded_wait: false,
            header: None,
            shard_packed: crate::shared::packed::ShardPacked::default(),
            started: Instant::now(),
        },
    );
    assert!(matches!(
        &transport.events[..],
        [TransportEvent::Fetched { id: JobId(9), result: Err(error), .. }]
            if error.is_record_read() && error.to_string().contains("rank 1: page checksum mismatch")
    ));
    transport.close().unwrap();
}

#[test]
fn space_pressure_survives_rank_events_and_aggregation() {
    for kind in [ErrorKind::StorageFull, ErrorKind::QuotaExceeded] {
        let frame = encode_event(
            Kind::Stored,
            JobId(7),
            &Err(Error::carrying(std::io::Error::from(kind))),
        );
        let (kind, id, result) = decode_event(&frame[5..]).unwrap();
        assert!(result.as_ref().unwrap_err().no_space());
        let mut transport = Sharded::new(staged(), Vec::new()).unwrap();
        transport.finish(
            id,
            Pending {
                kind,
                results: vec![Some(result)],
                invalidated: false,
                path: None,
                cleanup: None,
                max_active: Duration::ZERO,
                saw_excluded_wait: false,
                header: None,
                shard_packed: crate::shared::packed::ShardPacked::default(),
                started: Instant::now(),
            },
        );
        assert!(
            matches!(&transport.events[..], [TransportEvent::Stored { result: Err(error), .. }] if error.no_space())
        );
        transport.close().unwrap();
    }
}

#[cfg(unix)]
#[test]
fn wait_readable_wakes_promptly_on_incoming_frame() {
    let (a, b) = connected();
    let mut reader = Link::new(a).unwrap();
    let mut writer = Link::new(b).unwrap();
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        writer.send(&Writer::new(CLOSE).finish()).unwrap();
        writer
    });
    let started = Instant::now();
    reader.wait_readable(Duration::from_millis(500));
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(100),
        "wait_readable took {elapsed:?} instead of waking on incoming data"
    );
    let _writer = sender.join().unwrap();
    assert_eq!(reader.receive().unwrap(), Some((CLOSE, Vec::new())));
}

#[cfg(unix)]
#[test]
fn wait_readable_waits_out_timeout_when_idle() {
    let (a, b) = connected();
    let mut reader = Link::new(a).unwrap();
    let mut writer = Link::new(b).unwrap();
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(80));
        writer.send(&Writer::new(CLOSE).finish()).unwrap();
        writer
    });
    let started = Instant::now();
    reader.wait_readable(Duration::from_millis(25));
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(15) && elapsed < Duration::from_millis(75),
        "wait_readable returned after {elapsed:?} instead of waiting out its 25 ms timeout"
    );
    assert_eq!(reader.receive().unwrap(), None);
    let _writer = sender.join().unwrap();
    assert_eq!(reader.receive().unwrap(), Some((CLOSE, Vec::new())));
}

#[test]
fn agree_prunes_page_only_leaves_after_row_intersection() {
    let dir = PathBuf::from("agree-test");
    let k1 = key(64, 1);
    let k2 = key(128, 2);
    let h1 = Header::new(
        &[geometry(64, &[("kv", 4096)], 4096)],
        [7; 32],
        [2; 16],
        k1,
        None,
        [0; 16],
        1,
        SystemTime::now(),
    )
    .unwrap();
    let h2 = Header::new(
        &[geometry(64, &[("kv", 4096)], 4096)],
        [7; 32],
        [2; 16],
        k2,
        Some(k1),
        [0; 16],
        1,
        SystemTime::now(),
    )
    .unwrap();
    let scanned = vec![
        Scanned {
            path: dir.join("1.ckpt"),
            header: h1.clone(),
            row: true,
            bytes: h1.length(true),
            modified: SystemTime::now(),
        },
        Scanned {
            path: dir.join("2.ckpt"),
            header: h2.clone(),
            row: true,
            bytes: h2.length(true),
            modified: SystemTime::now(),
        },
    ];
    let mut peer = HashMap::new();
    peer.insert(
        k1,
        PeerSummary {
            shape: shape(&h1).unwrap(),
            row: true,
            packed: crate::shared::packed::ShardPacked::default(),
        },
    );
    // Peer lacks k2's row: intersecting drops k2's row, leaving k2 as a page-only leaf.
    peer.insert(
        k2,
        PeerSummary {
            shape: shape(&h2).unwrap(),
            row: false,
            packed: crate::shared::packed::ShardPacked::default(),
        },
    );
    let agreed = agree(&scanned, &[peer]).unwrap();
    assert_eq!(agreed.get(&k1), Some(&true));
    assert!(!agreed.contains_key(&k2), "page-only leaf must be pruned");
}

fn insert_pending_store(
    transport: &mut Sharded,
    id: JobId,
    rank0: Result<u64>,
    path: PathBuf,
) {
    transport.pending.insert(
        (Kind::Stored, id),
        Pending {
            kind: Kind::Stored,
            results: vec![Some(rank0), None],
            invalidated: false,
            shard_packed: crate::shared::packed::ShardPacked::default(),
            path: Some(path),
            cleanup: None,
            max_active: Duration::ZERO,
            saw_excluded_wait: false,
            header: None,
            started: Instant::now(),
        },
    );
}

fn assert_invalidated(transport: &mut Sharded, expected_id: JobId) -> Error {
    match events(transport, 1).as_slice() {
        [TransportEvent::StoreInvalidated { id, error }] if *id == expected_id => {
            assert!(transport.pending.is_empty());
            error.clone()
        }
        other => panic!("expected StoreInvalidated for {expected_id:?}, got {other:?}"),
    }
}

#[test]
fn store_invalidated_matches_pending_store_and_propagates_across_ranks() {
    let dir = directory("store-invalidated");
    let fail_dir_sync = dir.join("fail-dir-sync");
    let (zero, peer) = connected();
    let mut peer = Link::new(peer).unwrap();
    let transfers = StoppedCopier::shared(&[geometry(64, &[("kv", 4096)], 4096)]).unwrap();
    let local = Staged::new(
        None,
        transfers,
        DiskThread::start_with_faults(
            "flare-shard-invalidated",
            crate::disk::Faults {
                fail_dir_sync: Some(fail_dir_sync.clone()),
                ..crate::disk::Faults::default()
            },
        )
        .unwrap(),
    );
    let mut transport = Sharded::new(local, vec![Link::new(zero).unwrap()]).unwrap();

    // Case 1: Peer sends `Kind::StoreInvalidated` over the wire while rank 0 failed pre-rename.
    // The pending `(Kind::Stored, id)` entry must match, complete, and surface `StoreInvalidated`.
    let first = record_file(&dir, 128);
    insert_pending_store(&mut transport, JobId(11), Err(invalid("pre-rename error")), first);
    peer.send(&encode_event(
        Kind::StoreInvalidated,
        JobId(11),
        &Err(invalid("dir sync failed")),
    ))
    .unwrap();
    let error = assert_invalidated(&mut transport, JobId(11));
    assert!(error.to_string().contains("pre-rename error"), "{error}");

    // Case 2: Peer sends `Kind::StoreInvalidated` while rank 0 wrote the record.
    // Rank 0 must clean up its file and surface `StoreInvalidated`.
    let second = record_file(&dir, 256);
    insert_pending_store(&mut transport, JobId(12), Ok(8192), second.clone());
    peer.send(&encode_event(
        Kind::StoreInvalidated,
        JobId(12),
        &Err(invalid("peer dir sync failed")),
    ))
    .unwrap();
    let error = assert_invalidated(&mut transport, JobId(12));
    assert!(
        error.to_string().contains("rank 1: peer dir sync failed"),
        "{error}"
    );
    assert!(!second.exists());

    // Case 3: Rank 0's local `Staged` emits `TransportEvent::StoreInvalidated` via fault injection
    // (`fail_dir_sync` on `store_empty`), and peer replies with a pre-rename failure.
    // `Sharded` must absorb rank 0's invalidation under `(Kind::Stored, id)` and emit
    // `StoreInvalidated` once the peer finishes.
    std::fs::write(&fail_dir_sync, b"fail").unwrap();
    let k3 = key(32, 0x33);
    let hdr = Header::new(
        &[geometry(64, &[("kv", 4096)], 4096)],
        [7; 32],
        [2; 16],
        k3,
        None,
        [0; 16],
        0,
        SystemTime::now(),
    )
    .unwrap();
    let tmp = dir.join(record::temporary_name(&k3));
    let final_path = dir.join(record::file_name(&k3));
    transport
        .store_empty(JobId(13), hdr, tmp, final_path)
        .unwrap();
    assert_eq!(reply(&mut peer).0, STORE_EMPTY);
    peer.send(&encode_event(
        Kind::Stored,
        JobId(13),
        &Err(invalid("peer write failed")),
    ))
    .unwrap();
    let error = assert_invalidated(&mut transport, JobId(13));
    assert!(
        error.to_string().contains("rank 0:") || error.to_string().contains("rank 1:"),
        "{error}"
    );

    drop(peer);
    let _ = transport.close();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn sharded_fetch_excluded_wait_tracks_slowest_active_rank() {
    let (zero, peer) = connected();
    let mut transport = Sharded::new(staged(), vec![Link::new(zero).unwrap()]).unwrap();
    let insert_pending_fetch = |transport: &mut Sharded, id: JobId, elapsed: Duration| {
        transport.pending.insert(
            (Kind::Fetched, id),
            Pending {
                kind: Kind::Fetched,
                results: vec![None, None],
                invalidated: false,
                path: None,
                cleanup: None,
                max_active: Duration::ZERO,
                saw_excluded_wait: false,
                header: None,
                shard_packed: crate::shared::packed::ShardPacked::default(),
                started: Instant::now() - elapsed,
            },
        );
    };

    // Case 1: Rank 1 finishes quickly without gate wait (10 ms wall, 0 ms wait) while rank 0
    // waits 140 ms at CopyEngineGate (150 ms wall, 10 ms active). Collective excluded_wait must
    // preserve rank 0's gate wait instead of collapsing to zero.
    insert_pending_fetch(&mut transport, JobId(101), Duration::from_millis(10));
    transport.record(
        Kind::Fetched,
        JobId(101),
        1,
        Ok(4096),
        Default::default(),
        Duration::ZERO,
    );
    transport
        .pending
        .get_mut(&(Kind::Fetched, JobId(101)))
        .unwrap()
        .started -= Duration::from_millis(140);
    transport.record(
        Kind::Fetched,
        JobId(101),
        0,
        Ok(4096),
        Default::default(),
        Duration::from_millis(140),
    );
    match transport.events.pop() {
        Some(TransportEvent::Fetched {
            id: JobId(101),
            result: Ok(4096),
            excluded_wait,
        }) => {
            assert!(
                excluded_wait >= Duration::from_millis(120)
                    && excluded_wait <= Duration::from_millis(150),
                "expected ~140 ms excluded_wait, got {excluded_wait:?}"
            );
        }
        other => panic!("unexpected event for case 1: {other:?}"),
    }

    // Case 2: Rank 1 finishes fast (10 ms wall, 0 ms wait) while rank 0 has a slow disk
    // (150 ms wall, 0 ms wait). No rank waited at a gate, so collective excluded_wait is zero.
    insert_pending_fetch(&mut transport, JobId(102), Duration::from_millis(10));
    transport.record(
        Kind::Fetched,
        JobId(102),
        1,
        Ok(4096),
        Default::default(),
        Duration::ZERO,
    );
    transport
        .pending
        .get_mut(&(Kind::Fetched, JobId(102)))
        .unwrap()
        .started -= Duration::from_millis(140);
    transport.record(
        Kind::Fetched,
        JobId(102),
        0,
        Ok(4096),
        Default::default(),
        Duration::ZERO,
    );
    assert!(matches!(
        transport.events.pop(),
        Some(TransportEvent::Fetched {
            id: JobId(102),
            result: Ok(4096),
            excluded_wait,
        }) if excluded_wait.is_zero()
    ));

    // Case 3: Rank 1 waited 50 ms at a gate (60 ms wall, 10 ms active) while rank 0 has a slow
    // disk (150 ms wall, 0 ms wait). Collective excluded_wait must stay near zero so the slow
    // peer disk is never masked.
    insert_pending_fetch(&mut transport, JobId(103), Duration::from_millis(60));
    transport.record(
        Kind::Fetched,
        JobId(103),
        1,
        Ok(4096),
        Default::default(),
        Duration::from_millis(50),
    );
    transport
        .pending
        .get_mut(&(Kind::Fetched, JobId(103)))
        .unwrap()
        .started -= Duration::from_millis(90);
    transport.record(
        Kind::Fetched,
        JobId(103),
        0,
        Ok(4096),
        Default::default(),
        Duration::ZERO,
    );
    match transport.events.pop() {
        Some(TransportEvent::Fetched {
            id: JobId(103),
            result: Ok(4096),
            excluded_wait,
        }) => {
            assert!(
                excluded_wait <= Duration::from_millis(10),
                "slow peer disk must not be masked, got excluded_wait={excluded_wait:?}"
            );
        }
        other => panic!("unexpected event for case 3: {other:?}"),
    }

    drop(peer);
    let _ = transport.close();
}

#[test]
fn shard_packed_propagates_across_summary_agreement_and_live_store_events() {
    use crate::shared::{
        packed::crc32,
        wire::{
            PackedOffer, PackedUnit,
            packed_unit::{Kind as UnitKind, Representation},
        },
    };
    let page_profile = [0xA1; 32];
    let row_profile = [0xB2; 32];
    let identity = [1u8; 32];
    let fingerprint = [2u8; 16];
    let g = vec![geometry(64, &[("kv", 4096)], 4096)];
    let k = key(64, 9);
    let raw_h = Header::new(
        &g,
        identity,
        fingerprint,
        k,
        None,
        [4; 16],
        1,
        SystemTime::now(),
    )
    .unwrap();
    let peer_offer = PackedOffer {
        first_page: 0,
        units: vec![
            PackedUnit {
                kind: UnitKind::Page as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: page_profile.to_vec(),
                original_length: 4096,
                stored_length: 6,
                replicas: Vec::new(),
                stored_crc: crc32(b"page-p"),
                original_crc: 1,
                raw_xxh3: 0,
            },
            PackedUnit {
                kind: UnitKind::Row as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: row_profile.to_vec(),
                original_length: 4096,
                stored_length: 5,
                replicas: Vec::new(),
                stored_crc: crc32(b"row-p"),
                original_crc: 2,
                raw_xxh3: 0,
            },
        ],
    };
    let peer_h = raw_h.clone().with_packed(peer_offer).unwrap();

    // 1. Startup summary agreement merges peer's v4 profiles onto rank 0's raw v3 record.
    let dir = std::env::temp_dir().join(format!(
        "selene-shard-packed-prop-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let r0_scan = Scanned {
        path: dir.join(record::file_name(&k)),
        header: raw_h.clone(),
        row: true,
        bytes: raw_h.length(true),
        modified: SystemTime::now(),
    };
    let r1_scan = Scanned {
        path: dir.join(record::file_name(&k)),
        header: peer_h.clone(),
        row: true,
        bytes: peer_h.length(true),
        modified: SystemTime::now(),
    };
    let wire = summary(&[r1_scan]).unwrap();
    let decoded_peer = decode_summary(&wire[5..]).unwrap();
    let (agreed, shard_packed) = agree_with_packed(&[r0_scan.clone()], &[decoded_peer]).unwrap();
    assert_eq!(agreed.get(&k), Some(&true));
    let sp = shard_packed.get(&k).expect("peer v4 format must propagate");
    assert!(sp.packed);
    assert_eq!(sp.page_profiles, vec![page_profile]);
    assert_eq!(sp.row_profiles, vec![row_profile]);

    // 2. Live Sharded transport merges peer's packed Stored event when rank 0 wrote raw v3.
    let (zero_stream, peer_stream) = connected();
    let local_link = Link::new(zero_stream).unwrap();
    let mut peer_link = Link::new(peer_stream).unwrap();
    let mut sharded = Sharded::new(staged(), vec![local_link]).unwrap();
    insert_pending_store(
        &mut sharded,
        JobId(77),
        Ok(raw_h.length(true)),
        dir.join(record::file_name(&k)),
    );
    peer_link
        .send(&encode_event_full(
            Kind::Stored,
            JobId(77),
            &Ok(peer_h.length(true)),
            Duration::ZERO,
            Some(sp),
        ))
        .unwrap();
    let mut events = Vec::new();
    for _ in 0..100 {
        sharded.poll(&mut events).unwrap();
        if !events.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(matches!(
        events.as_slice(),
        [TransportEvent::Stored { id: JobId(77), result: Ok(_), .. }]
    ));
    let taken = sharded
        .take_shard_packed(JobId(77))
        .expect("live peer packed summary must be available on Stored completion");
    assert_eq!(taken, *sp);
    drop(peer_link);
    let _ = sharded.close();

    // 3. DiskStore announces merged ShardPacked (both live and after RowDropped), even when
    //    rank zero's local header is raw v3.
    let lock = crate::testing::directory_lock(&dir).unwrap();
    let transport = Box::new(staged());
    let mut store = crate::disk_store::DiskStore::new(
        lock,
        identity,
        fingerprint,
        1 << 20,
        g,
        vec![r0_scan],
        transport,
    )
    .unwrap();
    store.set_shard_packed(shard_packed);
    let wake = std::sync::Arc::new(tokio::sync::Notify::new());
    let announcer = crate::pool::Announcer::new(wake);
    store.announce_records(announcer.clone());
    assert!(crate::store::TierStore::record_is_packed(&store, k));
    let entry = store.announced_entry(&k).expect("announced entry");
    assert!(entry.packed);
    assert_eq!(
        entry.required_profiles,
        vec![page_profile.to_vec(), row_profile.to_vec()]
    );
    let snap = announcer.snapshot();
    assert_eq!(snap.entries.len(), 1);
    assert!(snap.entries[0].packed);
    assert_eq!(
        snap.entries[0].required_profiles,
        vec![page_profile.to_vec(), row_profile.to_vec()]
    );
    // Dropping the row narrows required_profiles to page_profiles while keeping packed = true.
    store.index_mut().drop_row(&k);
    store.flush_announcements();
    let after_drop = store.announced_entry(&k).expect("page-only announced entry");
    assert!(after_drop.packed);
    assert_eq!(after_drop.required_profiles, vec![page_profile.to_vec()]);
    let snap_after = announcer.snapshot();
    assert_eq!(snap_after.entries.len(), 1);
    assert!(snap_after.entries[0].packed);
    assert_eq!(
        snap_after.entries[0].required_profiles,
        vec![page_profile.to_vec()]
    );
    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}
