/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{fs, io, net::Ipv4Addr, path::Path};

use flare_helios::{
    core::naming::platform_from_pci,
    execution::roce_fabric::{Fabric, Selection, ipv4_subnet_mask, link_local, port1_active},
};

use super::{Check, CheckStatus, parse_u64_param};

const CONNECTX_7: u32 = 0x1021_15b3;
// NVIDIA's Spark setup guide uses MTU 9000 for a direct pair and 1500 for rings
// and switches. Set this to Some(9000) only after qualifying the intended fabric.
const PREFERRED_MTU: Option<u32> = None;

fn pci_id(device: &Path) -> Option<u32> {
    let read_id = |name| u16::try_from(parse_u64_param(&read(&device.join(name))?)?).ok();
    // NVML packs the device ID in the upper half and the vendor ID in the lower half.
    Some((u32::from(read_id("device")?) << 16) | u32::from(read_id("vendor")?))
}

fn read(file: &Path) -> Option<String> {
    fs::read_to_string(file).ok().map(|s| s.trim().to_owned())
}

pub(super) fn check_host(
    sysfs: &Path,
    roce: &Selection,
    discover: impl FnOnce(&Selection) -> flare_helios::Result<Fabric>,
) -> Option<Check> {
    let mut gb10 = false;
    let mut cx7 = false;
    for id in fs::read_dir(sysfs.join("bus/pci/devices"))
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|device| pci_id(&device.path()))
    {
        gb10 |= platform_from_pci(id) == Some("gb10");
        cx7 |= id == CONNECTX_7;
    }
    if !gb10 {
        return None;
    }
    if !cx7 {
        return Some(result(
            CheckStatus::NotApplicable,
            Some("No ConnectX-7 PCI device".into()),
            "This host has no ConnectX-7 adapter.".into(),
            None,
        ));
    }
    Some(check_fabric(sysfs, roce, discover))
}

fn check_fabric(
    sysfs: &Path,
    roce: &Selection,
    discover: impl FnOnce(&Selection) -> flare_helios::Result<Fabric>,
) -> Check {
    match inspect(sysfs, roce, discover) {
        Ok(outcome) => outcome,
        Err(error) => result(
            CheckStatus::Unverified,
            Some("RDMA device list unreadable".into()),
            format!("Could not list RDMA devices in /sys/class/infiniband: {error}."),
            Some("Check access to /sys/class/infiniband on this host."),
        ),
    }
}

fn result(
    status: CheckStatus,
    actual: Option<String>,
    detail: String,
    remediation: Option<&str>,
) -> Check {
    Check {
        id: "spark.cx7".into(),
        name: "ConnectX-7 fabric".into(),
        status,
        expected: Some(
            "An active ConnectX-7 link with an assigned IPv4 address and a RoCEv2 GID".into(),
        ),
        actual,
        detail,
        remediation: remediation.map(str::to_owned),
    }
}

fn inspect(
    sysfs: &Path,
    roce: &Selection,
    discover: impl FnOnce(&Selection) -> flare_helios::Result<Fabric>,
) -> io::Result<Check> {
    let root = sysfs.join("class/infiniband");
    let mut devices = match fs::read_dir(&root) {
        Ok(entries) => entries.collect::<io::Result<Vec<_>>>()?,
        Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(error),
    };
    devices.retain(|device| pci_id(&device.path().join("device")) == Some(CONNECTX_7));
    devices.sort_by_key(|device| device.file_name());
    if devices.is_empty() {
        return Ok(result(
            CheckStatus::Warn,
            Some("No ConnectX-7 RDMA devices".into()),
            "ConnectX-7 is present on PCI, but the kernel exposes no CX7 RDMA devices.".into(),
            Some(
                "Check that the ConnectX-7 adapter is visible and the mlx5 RDMA driver is loaded.",
            ),
        ));
    }

    let mut active = Vec::new();
    let mut unreadable = Vec::new();
    for device in &devices {
        let name = device.file_name().to_string_lossy().into_owned();
        match port1_active(&device.path()) {
            Ok(true) => active.push(name),
            Ok(false) => {}
            Err(_) => unreadable.push(name),
        }
    }
    if active.is_empty() {
        if !unreadable.is_empty() {
            let names = unreadable.join(", ");
            return Ok(result(
                CheckStatus::Unverified,
                Some(format!("Unreadable link state: {names}")),
                format!("Could not read the link state for {names}."),
                Some("Check the host's RDMA port state in /sys/class/infiniband."),
            ));
        }
        let names: Vec<_> = devices
            .iter()
            .map(|device| device.file_name().to_string_lossy().into_owned())
            .collect();
        return Ok(result(
            CheckStatus::Warn,
            Some("No active ConnectX-7 links".into()),
            format!(
                "No active ConnectX-7 RDMA links ({}) for multi-host serving.",
                names.join(", ")
            ),
            Some("Connect a CX7 port to a peer or switch and bring up its network interface."),
        ));
    }

    // Use the same device selection, per-device GID indices and assigned-address verification as
    // serving.
    let fabric = discover(roce);
    let mut ready = Vec::new();
    if let Ok(fabric) = &fabric {
        let mut unresolved = Vec::new();
        for (idx, endpoint) in fabric.endpoints.iter().enumerate() {
            // Serving discovers every RDMA adapter. This check covers ConnectX-7 devices.
            if !active.contains(&endpoint.name) {
                continue;
            }
            let Some((address, prefix)) = endpoint.ipv4 else {
                unresolved.push(endpoint.name.as_str());
                continue;
            };
            let Some(gid_index) = fabric.gid_index_for(idx) else {
                unresolved.push(endpoint.name.as_str());
                continue;
            };
            let netdev = root
                .join(&endpoint.name)
                .join(format!("ports/1/gid_attrs/ndevs/{gid_index}"));
            let Some(interface) = read(&netdev) else {
                unresolved.push(endpoint.name.as_str());
                continue;
            };
            let mtu = read(&sysfs.join("class/net").join(&interface).join("mtu"))
                .and_then(|mtu| mtu.parse().ok());
            ready.push(Interface {
                device: &endpoint.name,
                interface,
                gid_index,
                address,
                prefix,
                mtu,
            });
        }
        if let Some((first_ready, rest_ready)) = ready.split_first() {
            let listed = ready
                .iter()
                .map(Interface::describe)
                .collect::<Vec<_>>()
                .join(", ");
            let rest_gids: Vec<u32> = rest_ready.iter().map(|port| port.gid_index).collect();
            let gid_label = format_gid_indices(first_ready.gid_index, &rest_gids);
            let mut detail = format!(
                "{} of {} active CX7 devices supply IPv4 endpoints for serving at RoCEv2 GID {gid_label}: {listed}. RoCE queue pairs use IP traffic class {}{}.",
                ready.len(),
                active.len(),
                fabric.traffic_class,
                if fabric.traffic_class == 0 { " (best effort)" } else { "" },
            );
            let mut warnings = configuration_warnings(&ready);
            if ready.iter().any(Interface::is_link_local) {
                detail.push_str(" Link-local IPv4 requires an LLDP-confirmed direct peer.");
            }
            let unselected: Vec<_> = active
                .iter()
                .filter(|name| {
                    !fabric
                        .endpoints
                        .iter()
                        .any(|endpoint| &endpoint.name == *name)
                })
                .map(String::as_str)
                .collect();
            if !unselected.is_empty() {
                // With `[roce] devices`, discovery admits only the named devices and rejects a
                // named device it cannot use, so every other unselected device is excluded by it.
                detail.push_str(&if roce.devices.is_empty() {
                    format!(" Serving discovery did not select {}.", unselected.join(", "))
                } else {
                    format!(" The [roce] devices setting excludes {}.", unselected.join(", "))
                });
            }
            if !unresolved.is_empty() {
                warnings.push(format!(
                    "Could not resolve a local IPv4 address and prefix for {}.",
                    unresolved.join(", ")
                ));
            }
            if !unreadable.is_empty() {
                warnings.push(format!(
                    "Could not read the link state for {}.",
                    unreadable.join(", ")
                ));
            }
            if warnings.is_empty() {
                return Ok(result(CheckStatus::Pass, Some(listed), detail, None));
            }
            detail.push(' ');
            detail.push_str(&warnings.join(" "));
            return Ok(result(
                CheckStatus::Warn,
                Some(listed),
                detail,
                Some("Check IPv4 subnet and MTU settings against the intended peers and switch."),
            ));
        }
    }

    let reason = match fabric {
        Err(error) => error.to_string(),
        Ok(fabric) => {
            let gid_label = match fabric.gid_indices.split_first() {
                Some((&first, rest)) => format_gid_indices(first, rest),
                None => format!("index {}", fabric.gid_index()),
            };
            format!(
                "discovery could not verify a local IPv4 address and prefix on a ConnectX-7 device at RoCEv2 GID {gid_label}"
            )
        }
    };
    Ok(result(
        CheckStatus::Warn,
        Some("No usable ConnectX-7 IPv4 endpoint".into()),
        format!("Active ConnectX-7 links ({}): {reason}.", active.join(", ")),
        Some(if roce.devices.is_empty() {
            "Check the IPv4 addresses, prefixes, and RoCEv2 GID entries on the ConnectX-7 interfaces."
        } else {
            "Check [roce] devices in the Flare configuration against the active RDMA devices, and the IPv4 addresses, prefixes, and RoCEv2 GID entries on the ConnectX-7 interfaces."
        }),
    ))
}

fn format_gid_indices(first: u32, rest: &[u32]) -> String {
    if rest.iter().all(|&g| g == first) {
        format!("index {first}")
    } else {
        format!(
            "indices [{}]",
            std::iter::once(first)
                .chain(rest.iter().copied())
                .map(|g| g.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

struct Interface<'a> {
    device: &'a str,
    interface: String,
    gid_index: u32,
    address: Ipv4Addr,
    prefix: u8,
    mtu: Option<u32>,
}

impl Interface<'_> {
    fn is_link_local(&self) -> bool {
        link_local((u32::from(self.address), self.prefix))
    }

    fn describe(&self) -> String {
        let mtu = self
            .mtu
            .map_or_else(String::new, |mtu| format!(", MTU {mtu}"));
        format!(
            "{} ({}, {}/{}{mtu})",
            self.device, self.interface, self.address, self.prefix
        )
    }
}

fn configuration_warnings(ports: &[Interface<'_>]) -> Vec<String> {
    let mut warnings = Vec::new();
    for (i, port) in ports.iter().enumerate() {
        let name = &port.interface;
        let address = u32::from(port.address);
        let host_bits = !ipv4_subnet_mask(port.prefix);
        let host = address & host_bits;
        if matches!(port.prefix, 0 | 32) || (port.prefix < 31 && (host == 0 || host == host_bits)) {
            warnings.push(format!(
                "Review {name}'s IPv4 subnet ({}/{}).",
                port.address, port.prefix
            ));
        }

        match (port.mtu, PREFERRED_MTU) {
            (Some(mtu), Some(preferred)) if mtu < preferred => {
                warnings.push(format!(
                    "{name}'s MTU {mtu} is below the preferred {preferred}. A larger MTU can reduce packet overhead when the full path supports it."
                ));
            }
            (None, _) => warnings.push(format!("Could not read the MTU for {name}.")),
            _ => {}
        }

        for other in &ports[..i] {
            if port.interface == other.interface || (port.is_link_local() && other.is_link_local())
            {
                continue;
            }
            let mask = ipv4_subnet_mask(port.prefix.min(other.prefix));
            if address & mask == u32::from(other.address) & mask {
                warnings.push(format!(
                    "IPv4 subnets overlap on {} and {name}.",
                    other.interface
                ));
            }
        }
    }
    warnings
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::doctor::{GpuProbe, Interconnect, Report, evaluate_linux_host, render};
    use crate::inspect::Canvas;
    use flare_helios::execution::roce_fabric;

    fn write(root: &Path, path: &str, content: &str) {
        let file = root.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, content).unwrap();
    }

    fn add_spark(sysfs: &Path) {
        write(sysfs, "bus/pci/devices/000f:01:00.0/vendor", "0x10de\n");
        write(sysfs, "bus/pci/devices/000f:01:00.0/device", "0x2e12\n");
        write(sysfs, "bus/pci/devices/0000:01:00.0/vendor", "0x15b3\n");
        write(sysfs, "bus/pci/devices/0000:01:00.0/device", "0x1021\n");
    }

    fn report(sysfs: &Path, prefix: impl Fn(&str, Ipv4Addr) -> Option<u8>) -> Report {
        report_selected(sysfs, &Selection::default(), prefix)
    }

    fn report_selected(
        sysfs: &Path,
        roce: &Selection,
        prefix: impl Fn(&str, Ipv4Addr) -> Option<u8>,
    ) -> Report {
        evaluate_linux_host(
            GpuProbe {
                gpus: Vec::new(),
                interconnect: Interconnect::SingleGpu,
                notes: Vec::new(),
            },
            sysfs,
            &sysfs.join("params"),
            &sysfs.join("cmdline"),
            roce,
            |roce| {
                roce_fabric::discover_in(&sysfs.join("class/infiniband"), roce, prefix, |_| {
                    Default::default()
                })
            },
        )
    }

    fn cx7(report: &Report) -> &Check {
        report
            .checks
            .iter()
            .find(|check| check.id == "spark.cx7")
            .unwrap()
    }

    #[test]
    fn cx7_readiness_requires_a_live_ipv4_address_at_the_serving_gid_index() {
        let dir = tempfile::tempdir().unwrap();
        let sysfs = dir.path();
        add_spark(sysfs);
        let no_driver = report(sysfs, |_, _| None);
        assert!(no_driver.ok);
        assert_eq!(cx7(&no_driver).status, CheckStatus::Warn);
        assert!(
            cx7(&no_driver)
                .detail
                .contains("kernel exposes no CX7 RDMA devices")
        );
        assert!(render(&no_driver, Canvas::sized(100, false)).contains("1 warning,"));

        let root = sysfs.join("class/infiniband");
        let port = root.join("roce0/ports/1");
        write(&root, "roce0/device/vendor", "0x15b3\n");
        write(&root, "roce0/device/device", "0x1021\n");
        write(&root, "roce1/device/vendor", "0x15b3\n");
        write(&root, "roce1/device/device", "0x1021\n");
        write(&root, "roce1/ports/1/state", "1: DOWN\n");
        write(&port, "state", "1: DOWN\n");
        let no_links = report(sysfs, |_, _| None);
        assert!(no_links.ok);
        assert_eq!(cx7(&no_links).status, CheckStatus::Warn);
        assert!(
            cx7(&no_links)
                .detail
                .contains("No active ConnectX-7 RDMA links")
        );
        write(&port, "state", "4: ACTIVE\n");
        write(&port, "gid_attrs/ndevs/3", "enp1s0f0np0\n");
        write(&port, "gids/3", "0000:0000:0000:0000:0000:ffff:c0a8:0b02\n");
        write(sysfs, "class/net/enp1s0f0np0/mtu", "9000\n");

        let inspect = |has_ip| {
            report(sysfs, |netdev, addr| {
                (has_ip && netdev == "enp1s0f0np0" && addr.octets() == [192, 168, 11, 2])
                    .then_some(24)
            })
        };
        write(&port, "gid_attrs/types/3", "RoCE v1\n");
        assert_eq!(cx7(&inspect(true)).status, CheckStatus::Warn);
        write(&port, "gid_attrs/types/3", "RoCE v2\n");
        assert_eq!(cx7(&inspect(false)).status, CheckStatus::Warn);
        let report = inspect(true);
        let ready = cx7(&report);
        assert!(report.ok);
        assert_eq!(ready.status, CheckStatus::Pass, "{}", ready.detail);
        assert!(
            ready
                .actual
                .as_deref()
                .unwrap()
                .contains("enp1s0f0np0, 192.168.11.2/24, MTU 9000")
        );
        write(sysfs, "class/net/enp1s0f0np0/mtu", "1500\n");
        let standard_mtu = inspect(true);
        assert!(standard_mtu.ok);
        assert_eq!(cx7(&standard_mtu).status, CheckStatus::Pass);
        assert!(cx7(&standard_mtu).detail.contains("MTU 1500"));
        fs::remove_file(sysfs.join("class/net/enp1s0f0np0/mtu")).unwrap();
        let unreadable_mtu = inspect(true);
        assert_eq!(cx7(&unreadable_mtu).status, CheckStatus::Warn);
        assert!(
            cx7(&unreadable_mtu)
                .detail
                .contains("Could not read the MTU")
        );
        fs::remove_file(port.join("state")).unwrap();
        let unreadable_link = inspect(true);
        assert!(!unreadable_link.all_verified);
        assert_eq!(cx7(&unreadable_link).status, CheckStatus::Unverified);
    }

    #[test]
    fn cx7_preflight_reports_unselected_devices_and_unresolved_prefixes() {
        let dir = tempfile::tempdir().unwrap();
        let sysfs = dir.path();
        add_spark(sysfs);
        for i in 0..3 {
            let device = sysfs.join(format!("class/infiniband/roce{i}"));
            write(&device, "device/vendor", "0x15b3\n");
            write(&device, "device/device", "0x1021\n");
            write(&device, "ports/1/state", "4: ACTIVE\n");
            if i == 2 {
                continue;
            }
            write(&device, "ports/1/gid_attrs/types/3", "RoCE v2\n");
            write(&device, "ports/1/gid_attrs/ndevs/3", &format!("eth{i}\n"));
            write(
                &device,
                "ports/1/gids/3",
                &format!("0000:0000:0000:0000:0000:ffff:c0a8:{i:02x}02\n"),
            );
            write(sysfs, &format!("class/net/eth{i}/mtu"), "9000\n");
        }
        let ready = report(sysfs, |_, _| Some(24));
        let check = cx7(&ready);
        assert_eq!(check.status, CheckStatus::Pass, "{}", check.detail);
        assert!(check.detail.contains("2 of 3 active CX7 devices"));
        assert!(
            check
                .detail
                .contains("Serving discovery did not select roce2.")
        );
        assert!(check.detail.contains("traffic class 0 (best effort)."));

        let selection = Selection {
            devices: vec!["roce1".into()],
            traffic_class: 106,
        };
        let selected = report_selected(sysfs, &selection, |_, _| Some(24));
        let check = cx7(&selected);
        assert_eq!(check.status, CheckStatus::Pass, "{}", check.detail);
        assert!(check.detail.contains("1 of 3 active CX7 devices"), "{}", check.detail);
        assert!(check.actual.as_deref().unwrap().starts_with("roce1 (eth1"));
        assert!(check.detail.contains("traffic class 106."), "{}", check.detail);
        assert!(
            check.detail.contains("The [roce] devices setting excludes roce0, roce2."),
            "{}",
            check.detail
        );
        let unusable = Selection {
            devices: vec!["roce2".into()],
            ..selection
        };
        let rejected = report_selected(sysfs, &unusable, |_, _| Some(24));
        let check = cx7(&rejected);
        assert_eq!(check.status, CheckStatus::Warn, "{}", check.detail);
        assert!(
            check.detail.contains("selected RoCE device roce2 has no RoCEv2 IPv4 GID"),
            "{}",
            check.detail
        );
        assert!(check.remediation.as_deref().unwrap().contains("[roce] devices"));

        let unresolved = report(sysfs, |netdev, _| (netdev == "eth0").then_some(24));
        assert!(unresolved.ok);
        let check = cx7(&unresolved);
        assert_eq!(check.status, CheckStatus::Warn, "{}", check.detail);
        assert!(
            check
                .detail
                .contains("Serving discovery did not select roce2.")
        );
        assert!(
            check
                .detail
                .contains("Could not resolve a local IPv4 address and prefix for roce1.")
        );
    }

    #[test]
    fn cx7_subnets_accept_point_to_point_prefixes_and_flag_overlap() {
        let mut interfaces = [
            Interface {
                device: "roce0",
                interface: "enp1s0f0np0".into(),
                gid_index: 3,
                address: Ipv4Addr::new(192, 168, 0, 0),
                prefix: 31,
                mtu: Some(9000),
            },
            Interface {
                device: "roce1",
                interface: "enp1s0f1np1".into(),
                gid_index: 3,
                address: Ipv4Addr::new(192, 168, 1, 15),
                prefix: 24,
                mtu: Some(9000),
            },
        ];
        assert!(configuration_warnings(&interfaces).is_empty());
        interfaces[1].address = Ipv4Addr::new(192, 168, 0, 15);
        assert!(
            configuration_warnings(&interfaces)
                .join(" ")
                .contains("subnets overlap")
        );
        interfaces[1].prefix = 32;
        assert!(
            configuration_warnings(&interfaces)
                .join(" ")
                .contains("192.168.0.15/32")
        );
        interfaces[0].address = Ipv4Addr::new(169, 254, 1, 2);
        interfaces[1].address = Ipv4Addr::new(169, 254, 2, 2);
        interfaces.iter_mut().for_each(|port| port.prefix = 16);
        assert!(configuration_warnings(&interfaces).is_empty());
    }

    #[test]
    fn cx7_readiness_handles_distinct_per_hca_gid_indices() {
        let dir = tempfile::tempdir().unwrap();
        let sysfs = dir.path();
        add_spark(sysfs);
        let root = sysfs.join("class/infiniband");
        for (dev, net, gid_idx, gid_hex) in [
            ("roce0", "enP2p1s0f0np0", 3, "c0a8:650a"),
            ("roce1", "enp1s0f0np0", 5, "c0a8:640a"),
        ] {
            write(&root, &format!("{dev}/device/vendor"), "0x15b3\n");
            write(&root, &format!("{dev}/device/device"), "0x1021\n");
            let port = root.join(dev).join("ports/1");
            write(&port, "state", "4: ACTIVE\n");
            write(
                &port,
                &format!("gid_attrs/ndevs/{gid_idx}"),
                &format!("{net}\n"),
            );
            write(&port, &format!("gid_attrs/types/{gid_idx}"), "RoCE v2\n");
            write(
                &port,
                &format!("gids/{gid_idx}"),
                &format!("0000:0000:0000:0000:0000:ffff:{gid_hex}\n"),
            );
            write(sysfs, &format!("class/net/{net}/mtu"), "9000\n");
        }
        // Decoy IPv6 RoCEv2 entry at index 3 on roce1 so reading a uniform ndevs/3 would fail.
        let roce1_port = root.join("roce1/ports/1");
        write(&roce1_port, "gid_attrs/ndevs/3", "decoy0\n");
        write(&roce1_port, "gid_attrs/types/3", "RoCE v2\n");
        write(
            &roce1_port,
            "gids/3",
            "fe80:0000:0000:0000:0200:00ff:fe00:0001\n",
        );

        let rep = report(sysfs, |netdev, _| {
            matches!(netdev, "enP2p1s0f0np0" | "enp1s0f0np0").then_some(24)
        });
        let check = cx7(&rep);
        assert!(rep.ok);
        assert_eq!(check.status, CheckStatus::Pass, "{}", check.detail);
        assert!(
            check.detail.contains("2 of 2 active CX7 devices"),
            "{}",
            check.detail
        );
        assert!(check.detail.contains("indices [3, 5]"), "{}", check.detail);
        assert!(check.detail.contains("enp1s0f0np0"), "{}", check.detail);
        assert!(!check.detail.contains("decoy0"), "{}", check.detail);

        // When no local IPv4 prefix resolves, the Warn fallback also reports all selected indices.
        let warn_rep = report(sysfs, |_, _| None);
        let warn_check = cx7(&warn_rep);
        assert_eq!(
            warn_check.status,
            CheckStatus::Warn,
            "{}",
            warn_check.detail
        );
        assert!(
            warn_check.detail.contains("indices [3, 5]"),
            "{}",
            warn_check.detail
        );
    }
}
