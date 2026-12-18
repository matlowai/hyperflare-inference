/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Connected rank control sockets: Unix sockets within a host, TCP between hosts.

use std::io::{self, IoSlice, Read, Write};
use std::net::{Shutdown, TcpStream};
#[cfg(unix)]
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

/// One coordinator-to-peer control connection.
///
/// Peers on the coordinator's host use a Unix socket pair. Peers on other hosts
/// connect over TCP; every step exchanges a few small messages, so TCP sends
/// without Nagle coalescing.
pub enum RankStream {
    #[cfg(unix)]
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl RankStream {
    /// Adopt a connected stream socket, choosing its transport from the socket's family.
    #[cfg(unix)]
    pub fn from_socket(socket: OwnedFd) -> io::Result<Self> {
        // SAFETY: getsockname writes at most `length` bytes into zeroed storage
        // large enough for every address family and does not retain the descriptor.
        let family = unsafe {
            let mut address: libc::sockaddr_storage = std::mem::zeroed();
            let mut length = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
            if libc::getsockname(
                socket.as_raw_fd(),
                (&mut address as *mut libc::sockaddr_storage).cast(),
                &mut length,
            ) != 0
            {
                return Err(io::Error::last_os_error());
            }
            address.ss_family as libc::c_int
        };
        let stream = match family {
            libc::AF_UNIX => Self::Unix(UnixStream::from(socket)),
            libc::AF_INET | libc::AF_INET6 => Self::Tcp(TcpStream::from(socket)),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "rank control sockets must be Unix or TCP stream sockets",
                ));
            }
        };
        stream.connected()?;
        if let Self::Tcp(stream) = &stream {
            stream.set_nodelay(true)?;
        }
        Ok(stream)
    }

    #[cfg(unix)]
    fn connected(&self) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.peer_addr().map(drop),
            Self::Tcp(stream) => stream.peer_addr().map(drop),
        }
    }

    #[cfg(unix)]
    pub(crate) fn raw_fd(&self) -> RawFd {
        match self {
            Self::Unix(stream) => stream.as_raw_fd(),
            Self::Tcp(stream) => stream.as_raw_fd(),
        }
    }

    pub fn set_nonblocking(&self, enabled: bool) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.set_nonblocking(enabled),
            Self::Tcp(stream) => stream.set_nonblocking(enabled),
        }
    }

    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.set_read_timeout(timeout),
            Self::Tcp(stream) => stream.set_read_timeout(timeout),
        }
    }

    pub fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.set_write_timeout(timeout),
            Self::Tcp(stream) => stream.set_write_timeout(timeout),
        }
    }

    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.shutdown(how),
            Self::Tcp(stream) => stream.shutdown(how),
        }
    }

    /// Wait up to `timeout` for readability, hangup (`POLLHUP`), or socket error (`POLLERR`)
    /// so the caller's next `read()` processes data or surfaces the peer error/disconnect.
    /// Returns `Ok(false)` on timeout or `EINTR` so active loops recheck local progress.
    #[cfg(unix)]
    pub(crate) fn poll_readable_once(&self, timeout: Duration) -> io::Result<bool> {
        let mut pollfd = [libc::pollfd {
            fd: self.raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        }];
        poll_fds_once(&mut pollfd, Some(timeout))
    }

    /// Wait until readable (or `POLLHUP`/`POLLERR`) up to `timeout` (or indefinitely when `None`),
    /// retrying transparently across `EINTR`.
    #[cfg(unix)]
    pub(crate) fn poll_readable_until(&self, timeout: Option<Duration>) -> io::Result<bool> {
        poll_single_until(self.raw_fd(), libc::POLLIN, timeout)
    }

    /// Wait until writable (or `POLLHUP`/`POLLERR`) up to `timeout`, retrying across `EINTR`.
    #[cfg(unix)]
    pub(crate) fn poll_writable_until(&self, timeout: Option<Duration>) -> io::Result<bool> {
        poll_single_until(self.raw_fd(), libc::POLLOUT, timeout)
    }

    /// Wait up to `timeout` for any of up to 16 rank control sockets to become readable
    /// (or report `POLLHUP`/`POLLERR`). Returns `Ok(false)` on timeout, empty slice, or `EINTR`.
    #[cfg(unix)]
    pub(crate) fn poll_any_readable(fds: &[RawFd], timeout: Duration) -> io::Result<bool> {
        if fds.is_empty() {
            return Ok(false);
        }
        if fds.len() > 16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "rank control poll supports at most sixteen descriptors",
            ));
        }
        let mut pollfds = [libc::pollfd {
            fd: -1,
            events: libc::POLLIN,
            revents: 0,
        }; 16];
        for (slot, &fd) in pollfds[..fds.len()].iter_mut().zip(fds) {
            slot.fd = fd;
        }
        poll_fds_once(&mut pollfds[..fds.len()], Some(timeout))
    }
}

#[cfg(unix)]
fn raw_poll(pollfds: &mut [libc::pollfd], timeout: Option<Duration>) -> libc::c_int {
    #[cfg(target_os = "linux")]
    {
        let ts = timeout.map(|d| libc::timespec {
            tv_sec: d.as_secs().min(libc::time_t::MAX as u64) as libc::time_t,
            tv_nsec: d.subsec_nanos() as libc::c_long,
        });
        let ts_ptr = ts
            .as_ref()
            .map_or(std::ptr::null(), |t| t as *const libc::timespec);
        // SAFETY: `pollfds` is valid for `pollfds.len()` entries, `ts_ptr` is null or valid,
        // and null `sigmask` leaves signal masks unchanged.
        unsafe {
            libc::ppoll(
                pollfds.as_mut_ptr(),
                pollfds.len() as libc::nfds_t,
                ts_ptr,
                std::ptr::null(),
            )
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let timeout_ms: libc::c_int = match timeout {
            None => -1,
            Some(d) if d.is_zero() => 0,
            Some(d) => d
                .as_nanos()
                .div_ceil(1_000_000)
                .min(libc::c_int::MAX as u128) as libc::c_int,
        };
        // SAFETY: `pollfds` is valid for `pollfds.len()` entries.
        unsafe { libc::poll(pollfds.as_mut_ptr(), pollfds.len() as libc::nfds_t, timeout_ms) }
    }
}

#[cfg(unix)]
fn check_poll_ready(pollfds: &[libc::pollfd]) -> io::Result<bool> {
    if pollfds.iter().any(|p| p.revents & libc::POLLNVAL != 0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "rank control socket descriptor is invalid",
        ));
    }
    Ok(true)
}

#[cfg(unix)]
fn poll_fds_once(pollfds: &mut [libc::pollfd], timeout: Option<Duration>) -> io::Result<bool> {
    let rc = raw_poll(pollfds, timeout);
    if rc > 0 {
        return check_poll_ready(pollfds);
    }
    if rc == 0 {
        return Ok(false);
    }
    let err = io::Error::last_os_error();
    if err.kind() == io::ErrorKind::Interrupted {
        Ok(false)
    } else {
        Err(err)
    }
}

#[cfg(unix)]
fn poll_single_until(
    fd: RawFd,
    events: libc::c_short,
    timeout: Option<Duration>,
) -> io::Result<bool> {
    let deadline = timeout.map(|d| Instant::now() + d);
    loop {
        let remaining = match deadline {
            None => None,
            Some(end) => {
                let left = end.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Ok(false);
                }
                Some(left)
            }
        };
        let mut pollfd = [libc::pollfd {
            fd,
            events,
            revents: 0,
        }];
        let rc = raw_poll(&mut pollfd, remaining);
        if rc > 0 {
            return check_poll_ready(&pollfd);
        }
        if rc == 0 {
            if deadline.is_none_or(|end| Instant::now() >= end) {
                return Ok(false);
            }
            continue;
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

#[cfg(unix)]
impl From<UnixStream> for RankStream {
    fn from(stream: UnixStream) -> Self {
        Self::Unix(stream)
    }
}

impl From<TcpStream> for RankStream {
    fn from(stream: TcpStream) -> Self {
        Self::Tcp(stream)
    }
}

impl Read for RankStream {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.read(buffer),
            Self::Tcp(stream) => stream.read(buffer),
        }
    }
}

impl Write for RankStream {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.write(buffer),
            Self::Tcp(stream) => stream.write(buffer),
        }
    }

    fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.write_vectored(bufs),
            Self::Tcp(stream) => stream.write_vectored(bufs),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.flush(),
            Self::Tcp(stream) => stream.flush(),
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn adopts_unix_and_tcp_sockets_by_family() {
        let (left, _right) = UnixStream::pair().unwrap();
        assert!(matches!(
            RankStream::from_socket(OwnedFd::from(left)).unwrap(),
            RankStream::Unix(_)
        ));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_server, _) = listener.accept().unwrap();
        match RankStream::from_socket(OwnedFd::from(client)).unwrap() {
            RankStream::Tcp(stream) => assert!(stream.nodelay().unwrap()),
            RankStream::Unix(_) => panic!("a TCP socket was adopted as a Unix socket"),
        }
    }

    #[test]
    fn rejects_unconnected_sockets() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        assert!(RankStream::from_socket(OwnedFd::from(listener)).is_err());
    }

    #[test]
    fn write_vectored_and_poll_readiness_work_on_unix_and_tcp() {
        for (mut sender, mut receiver) in [test_pair().unwrap(), test_tcp_pair().unwrap()] {
            assert!(!receiver.poll_readable_once(Duration::from_millis(2)).unwrap());
            let head = [1u8, 2, 3, 4, 5];
            let body = [10u8, 20, 30, 40];
            let mut written = 0usize;
            let total = head.len() + body.len();
            while written < total {
                let n = if written < head.len() {
                    sender
                        .write_vectored(&[IoSlice::new(&head[written..]), IoSlice::new(&body)])
                        .unwrap()
                } else {
                    sender.write(&body[written - head.len()..]).unwrap()
                };
                assert!(n > 0);
                written += n;
            }
            assert!(receiver.poll_readable_once(Duration::from_millis(50)).unwrap());
            let mut got = [0u8; 9];
            receiver.read_exact(&mut got).unwrap();
            assert_eq!(got, [1, 2, 3, 4, 5, 10, 20, 30, 40]);

            let fd = receiver.raw_fd();
            assert!(!RankStream::poll_any_readable(&[fd], Duration::from_millis(2)).unwrap());
            drop(sender);
            assert!(RankStream::poll_any_readable(&[fd], Duration::from_millis(50)).unwrap());
        }
        let too_many = [0 as RawFd; 17];
        assert!(RankStream::poll_any_readable(&too_many, Duration::from_millis(1)).is_err());
    }
}

#[cfg(test)]
pub(super) fn test_pair() -> std::io::Result<(RankStream, RankStream)> {
    #[cfg(unix)]
    {
        let (a, b) = UnixStream::pair()?;
        Ok((a.into(), b.into()))
    }
    #[cfg(windows)]
    {
        test_tcp_pair()
    }
}

#[cfg(test)]
pub(super) fn test_tcp_pair() -> std::io::Result<(RankStream, RankStream)> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let a = TcpStream::connect(listener.local_addr()?)?;
    let (b, _) = listener.accept()?;
    a.set_nodelay(true)?;
    b.set_nodelay(true)?;
    Ok((a.into(), b.into()))
}
