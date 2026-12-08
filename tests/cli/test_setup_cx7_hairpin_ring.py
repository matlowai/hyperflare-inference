# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for scripts/setup_cx7_hairpin_ring.sh ownership, cleanup, and verification."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "setup_cx7_hairpin_ring.sh"


def _write_ring4_config(path: Path) -> None:
    # Rank 1 forwards rail 0 between rank 0 (CW0 IP 10.1.0.1) and rank 2 (CCW0 IP 10.2.0.2).
    # Note rank 0's IP 10.1.0.1 is a string prefix of 10.1.0.10 to test address-prefix collisions.
    path.write_text(
        """
R0_CW0_DEV=enp1s0f0np0   R0_CW0_IP=10.1.0.1   R0_CW0_MAC=aa:bb:cc:dd:00:01
R0_CW1_DEV=enP2p1s0f0np0 R0_CW1_IP=10.1.1.1   R0_CW1_MAC=aa:bb:cc:dd:00:02
R0_CCW0_DEV=enp1s0f1np1  R0_CCW0_IP=10.4.0.2  R0_CCW0_MAC=aa:bb:cc:dd:00:03
R0_CCW1_DEV=enP2p1s0f1np1 R0_CCW1_IP=10.4.1.2 R0_CCW1_MAC=aa:bb:cc:dd:00:04

R1_CW0_DEV=enp1s0f0np0   R1_CW0_IP=10.2.0.1   R1_CW0_MAC=aa:bb:cc:dd:01:01
R1_CW1_DEV=enP2p1s0f0np0 R1_CW1_IP=10.2.1.1   R1_CW1_MAC=aa:bb:cc:dd:01:02
R1_CCW0_DEV=enp1s0f1np1  R1_CCW0_IP=10.1.0.2  R1_CCW0_MAC=aa:bb:cc:dd:01:03
R1_CCW1_DEV=enP2p1s0f1np1 R1_CCW1_IP=10.1.1.2 R1_CCW1_MAC=aa:bb:cc:dd:01:04

R2_CW0_DEV=enp1s0f0np0   R2_CW0_IP=10.3.0.1   R2_CW0_MAC=aa:bb:cc:dd:02:01
R2_CW1_DEV=enP2p1s0f0np0 R2_CW1_IP=10.3.1.1   R2_CW1_MAC=aa:bb:cc:dd:02:02
R2_CCW0_DEV=enp1s0f1np1  R2_CCW0_IP=10.2.0.2  R2_CCW0_MAC=aa:bb:cc:dd:02:03
R2_CCW1_DEV=enP2p1s0f1np1 R2_CCW1_IP=10.2.1.2 R2_CCW1_MAC=aa:bb:cc:dd:02:04

R3_CW0_DEV=enp1s0f0np0   R3_CW0_IP=10.4.0.1   R3_CW0_MAC=aa:bb:cc:dd:03:01
R3_CW1_DEV=enP2p1s0f0np0 R3_CW1_IP=10.4.1.1   R3_CW1_MAC=aa:bb:cc:dd:03:02
R3_CCW0_DEV=enp1s0f1np1  R3_CCW0_IP=10.3.0.2  R3_CCW0_MAC=aa:bb:cc:dd:03:03
R3_CCW1_DEV=enP2p1s0f1np1 R3_CCW1_IP=10.3.1.2 R3_CCW1_MAC=aa:bb:cc:dd:03:04
""".lstrip(),
        encoding="utf-8",
    )


MOCK_TC = r'''#!/usr/bin/env python3
"""Stateful tc stub modeling Linux cls_api.c priority-wide vs handle-scoped filter deletion."""
import json
import os
import sys
from pathlib import Path

STATE_PATH = Path(os.environ["MOCK_NET_STATE"])


def load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"qdiscs": {}, "filters": {}, "routes": {}, "neighs": {}, "mutations": []}


def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def norm_proto(proto):
    low = proto.lower()
    if low in ("ip", "0x0800", "0x800", "[2048]"):
        return "ip"
    if low.startswith("0x"):
        return f"0x{int(low, 16):04x}"
    if low.startswith("[") and low.endswith("]"):
        return f"0x{int(low[1:-1], 10):04x}"
    return low


def render_proto(proto):
    if proto == "ip":
        return "ip"
    if proto.startswith("0x"):
        # iproute2 prints custom ethertypes in decimal brackets by default.
        return f"[{int(proto, 16)}]"
    return proto


def norm_handle(h):
    return hex(int(h, 0))


def mac_pedit_lines(dst_mac, src_mac, eth_type_restore):
    dst_hex = dst_mac.replace(":", "").lower()
    src_hex = src_mac.replace(":", "").lower()
    lines = []
    idx = 0
    if eth_type_restore:
        lines.append(f"         key #{idx}  at eth+12: val 08000000 mask 0000ffff")
        idx += 1
    lines.append(f"         key #{idx}  at eth+0: val {dst_hex[0:8]} mask 00000000")
    idx += 1
    lines.append(f"         key #{idx}  at eth+4: val {dst_hex[8:12]}0000 mask 0000ffff")
    idx += 1
    lines.append(f"         key #{idx}  at eth+4: val 0000{src_hex[0:4]} mask ffff0000")
    idx += 1
    lines.append(f"         key #{idx}  at eth+8: val {src_hex[4:12]} mask 00000000")
    return lines


def render_entry(pref, entry):
    proto_str = render_proto(entry["proto"])
    kind = entry["kind"]
    chain = entry.get("chain", 0)
    handle = entry["handle"]
    lines = [f"filter protocol {proto_str} pref {pref} {kind} chain {chain} handle {handle}"]
    if "raw_body" in entry:
        lines.extend(entry["raw_body"])
        return "\n".join(lines)
    if entry["proto"] == "ip":
        lines.append("  eth_type ipv4")
        if entry.get("ip_proto"):
            lines.append(f"  ip_proto {entry['ip_proto']}")
        if entry.get("dst_ip"):
            dst_ip = entry["dst_ip"]
            if dst_ip.endswith("/32"):
                dst_ip = dst_ip[:-3]
            lines.append(f"  dst_ip {dst_ip}")
        if entry.get("dst_port"):
            lines.append(f"  dst_port {entry['dst_port']}")
    else:
        lines.append(f"  eth_type {entry['proto'][2:]}")
        if entry.get("dst_mac"):
            lines.append(f"  dst_mac {entry['dst_mac']}")
    if entry.get("skip_sw"):
        lines.append("  skip_sw")
    offload = entry.get("offload", "in_hw")
    if offload == "in_hw":
        lines.append("  in_hw in_hw_count 1")
    elif offload == "not_in_hw":
        lines.append("  not_in_hw")
    if entry.get("dst_mac_set") and entry.get("src_mac_set"):
        pedit_lines = mac_pedit_lines(
            entry["dst_mac_set"],
            entry["src_mac_set"],
            entry.get("eth_type_restore", False),
        )
        lines.append(f"        action order 1: pedit action pipe keys {len(pedit_lines)}")
        lines.extend(pedit_lines)
    if entry.get("redirect_dev"):
        lines.append(
            f"        action order 2: mirred (Egress Redirect to device {entry['redirect_dev']}) stolen"
        )
    return "\n".join(lines)


def main(argv):
    args = list(argv)
    if args and args[0] == "-s":
        args.pop(0)
    if len(args) < 2:
        sys.exit(2)
    obj, action = args[0], args[1]
    rest = args[2:]
    state = load_state()

    if obj == "qdisc" and action == "replace":
        dev = rest[rest.index("dev") + 1]
        kind = rest[-1]
        state["qdiscs"][dev] = kind
        state["mutations"].append(["tc", *argv])
        save_state(state)
        return

    if obj == "filter" and action == "show":
        dev = rest[rest.index("dev") + 1]
        pref = rest[rest.index("pref") + 1]
        req_chain = int(rest[rest.index("chain") + 1]) if "chain" in rest else None
        entries = state["filters"].get(dev, {}).get(pref, [])
        if req_chain is not None:
            entries = [e for e in entries if e.get("chain", 0) == req_chain]
        if not entries:
            return
        by_chain = {}
        for entry in entries:
            by_chain.setdefault(entry.get("chain", 0), []).append(entry)
        for chain_id in sorted(by_chain):
            chain_entries = by_chain[chain_id]
            first = chain_entries[0]
            print(
                f"filter protocol {render_proto(first['proto'])} pref {pref} {first['kind']} chain {chain_id}"
            )
            for entry in chain_entries:
                print(render_entry(pref, entry))
        return

    if obj == "filter" and action == "del":
        dev = rest[rest.index("dev") + 1]
        pref = rest[rest.index("pref") + 1]
        # Linux cls_api.c defaults unspecified chain on del to chain 0.
        chain = int(rest[rest.index("chain") + 1]) if "chain" in rest else 0
        state["mutations"].append(["tc", *argv])
        dev_filters = state["filters"].get(dev, {})
        entries = dev_filters.get(pref, [])
        if "handle" not in rest:
            # Linux cls_api.c removes all handles in the addressed chain when handle is omitted.
            remaining = [e for e in entries if e.get("chain", 0) != chain]
            if remaining:
                dev_filters[pref] = remaining
            else:
                dev_filters.pop(pref, None)
            save_state(state)
            return
        proto = norm_proto(rest[rest.index("protocol") + 1]) if "protocol" in rest else None
        handle = norm_handle(rest[rest.index("handle") + 1])
        kind = rest[-1] if rest[-1] in ("flower", "u32", "bpf") else None
        remaining = [
            e
            for e in entries
            if not (
                e.get("chain", 0) == chain
                and e["handle"] == handle
                and (proto is None or e["proto"] == proto)
                and (kind is None or e["kind"] == kind)
            )
        ]
        if len(remaining) == len(entries):
            print("RTNETLINK answers: No such file or directory", file=sys.stderr)
            sys.exit(2)
        if remaining:
            dev_filters[pref] = remaining
        else:
            dev_filters.pop(pref, None)
        save_state(state)
        return

    if obj == "filter" and action == "replace":
        dev = rest[rest.index("dev") + 1]
        chain = int(rest[rest.index("chain") + 1]) if "chain" in rest else 0
        proto = norm_proto(rest[rest.index("protocol") + 1])
        pref = rest[rest.index("pref") + 1]
        handle = norm_handle(rest[rest.index("handle") + 1])
        kind_idx = rest.index("flower")
        tail = rest[kind_idx + 1 :]
        entry = {
            "chain": chain,
            "proto": proto,
            "kind": "flower",
            "handle": handle,
            "skip_sw": "skip_sw" in tail,
            "offload": "in_hw",
            "eth_type_restore": False,
        }
        i = 0
        while i < len(tail):
            tok = tail[i]
            if tok == "ip_proto":
                entry["ip_proto"] = tail[i + 1]
                i += 2
            elif tok == "dst_port":
                entry["dst_port"] = tail[i + 1]
                i += 2
            elif tok == "dst_ip":
                entry["dst_ip"] = tail[i + 1]
                i += 2
            elif tok == "dst_mac":
                entry["dst_mac"] = tail[i + 1]
                i += 2
            elif tok == "munge" and tail[i + 1 : i + 4] == ["eth", "type", "set"]:
                entry["eth_type_restore"] = tail[i + 4].lower() == "0x0800"
                i += 5
            elif tok == "munge" and tail[i + 1 : i + 4] == ["eth", "dst", "set"]:
                entry["dst_mac_set"] = tail[i + 4]
                i += 5
            elif tok == "munge" and tail[i + 1 : i + 4] == ["eth", "src", "set"]:
                entry["src_mac_set"] = tail[i + 4]
                i += 5
            elif tok == "redirect" and tail[i + 1] == "dev":
                entry["redirect_dev"] = tail[i + 2]
                i += 3
            else:
                i += 1
        dev_filters = state["filters"].setdefault(dev, {})
        entries = dev_filters.setdefault(pref, [])
        same_chain = [e for e in entries if e.get("chain", 0) == chain]
        if same_chain and (same_chain[0]["proto"] != proto or same_chain[0]["kind"] != "flower"):
            print("RTNETLINK answers: File exists", file=sys.stderr)
            sys.exit(2)
        entries[:] = [
            e for e in entries if not (e.get("chain", 0) == chain and e["handle"] == handle)
        ]
        entries.append(entry)
        entries.sort(key=lambda e: (e.get("chain", 0), int(e["handle"], 16)))
        state["mutations"].append(["tc", *argv])
        save_state(state)
        return

    print(f"unsupported mock tc invocation: {argv}", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
'''


MOCK_IP = r'''#!/usr/bin/env python3
"""Stateful ip stub for setup_cx7_hairpin_ring.sh route and neighbor operations."""
import json
import os
import sys
from pathlib import Path

STATE_PATH = Path(os.environ["MOCK_NET_STATE"])


def load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"qdiscs": {}, "filters": {}, "routes": {}, "neighs": {}, "mutations": []}


def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def main(argv):
    obj, action = argv[0], argv[1]
    rest = argv[2:]
    state = load_state()

    for prefix in state.get("fail_ip_ops", []):
        if argv[: len(prefix)] == prefix:
            print(f"RTNETLINK answers: Operation not permitted (injected failure: {argv})", file=sys.stderr)
            sys.exit(2)

    if obj == "route" and action == "replace":
        dst = rest[0].removesuffix("/32")
        dev = rest[rest.index("dev") + 1]
        state["routes"][dst] = dev
        state["mutations"].append(["ip", *argv])
        save_state(state)
        return

    if obj == "route" and action == "del":
        dst = rest[0].removesuffix("/32")
        state["routes"].pop(dst, None)
        state["mutations"].append(["ip", *argv])
        save_state(state)
        return

    if obj == "route" and action == "show":
        dst = rest[rest.index("exact") + 1].removesuffix("/32") if "exact" in rest else rest[0].removesuffix("/32")
        route = state["routes"].get(dst)
        if isinstance(route, str):
            print(f"{dst} dev {route} scope link")
        elif isinstance(route, dict):
            via = f"via {route['via']} " if route.get("via") else ""
            print(f"{dst} {via}dev {route['dev']} scope link")
        return

    if obj == "route" and action == "get":
        dst = rest[0]
        override = state.get("route_get", {}).get(dst)
        if override is not None:
            print(override)
            return
        route = state["routes"].get(dst)
        dev = route["dev"] if isinstance(route, dict) else route
        if not dev:
            print(f"RTNETLINK answers: Network is unreachable ({dst})", file=sys.stderr)
            sys.exit(2)
        via = f"via {route['via']} " if isinstance(route, dict) and route.get("via") else ""
        print(f"{dst} {via}dev {dev} src 10.0.0.1 uid 0")
        return

    if obj == "neigh" and action == "replace":
        dst = rest[0]
        lladdr = rest[rest.index("lladdr") + 1]
        dev = rest[rest.index("dev") + 1]
        nud = rest[rest.index("nud") + 1].upper() if "nud" in rest else "PERMANENT"
        state["neighs"][f"{dev}:{dst}"] = {"lladdr": lladdr, "nud": nud}
        state["mutations"].append(["ip", *argv])
        save_state(state)
        return

    if obj == "neigh" and action == "del":
        dst = rest[0]
        dev = rest[rest.index("dev") + 1]
        state["neighs"].pop(f"{dev}:{dst}", None)
        state["mutations"].append(["ip", *argv])
        save_state(state)
        return

    if obj == "neigh" and action == "show":
        dst = rest[rest.index("to") + 1]
        dev = rest[rest.index("dev") + 1]
        rec = state["neighs"].get(f"{dev}:{dst}")
        if isinstance(rec, str):
            print(f"{dst} lladdr {rec} PERMANENT")
        elif isinstance(rec, dict):
            nud = rec.get("nud", "PERMANENT")
            print(f"{dst} lladdr {rec['lladdr']} {nud}")
        return

    print(f"unsupported mock ip invocation: {argv}", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
'''


def _make_harness(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in [("tc", MOCK_TC), ("ip", MOCK_IP)]:
        tool = bin_dir / name
        tool.write_text(body, encoding="utf-8")
        tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    config = tmp_path / "ring4.env"
    _write_ring4_config(config)
    state_path = tmp_path / "state.json"
    ownership_path = tmp_path / "hairpin.state"

    def run_helper(*extra_args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        env["MOCK_NET_STATE"] = str(state_path)
        return subprocess.run(
            [
                "bash",
                str(SCRIPT),
                "--config",
                str(config),
                "--rank",
                "1",
                "--state-file",
                str(ownership_path),
                *extra_args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def read_state() -> dict:
        if not state_path.exists():
            return {"qdiscs": {}, "filters": {}, "routes": {}, "neighs": {}, "mutations": []}
        return json.loads(state_path.read_text(encoding="utf-8"))

    def write_state(data: dict) -> None:
        state_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

    return run_helper, read_state, write_state


@pytest.mark.parametrize("extra", [[], ["--transit-ethertype", "0x88b5"]])
def test_sibling_handle_survives_apply_reapply_and_teardown(tmp_path: Path, extra: list[str]) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)
    proto = "0x88b5" if extra else "ip"
    sibling_ccw = {
        "proto": proto,
        "kind": "flower",
        "handle": "0x2",
        "raw_body": ["  dst_ip 10.99.0.99", "  skip_sw", "  in_hw in_hw_count 1"],
    }
    sibling_cw = {
        "proto": proto,
        "kind": "flower",
        "handle": "0x2",
        "raw_body": ["  dst_ip 10.99.0.98", "  skip_sw", "  in_hw in_hw_count 1"],
    }
    write_state(
        {
            "qdiscs": {"enp1s0f1np1": "clsact", "enp1s0f0np0": "clsact"},
            "filters": {
                "enp1s0f1np1": {"100": [sibling_ccw]},
                "enp1s0f0np0": {"100": [sibling_cw]},
            },
            "routes": {},
            "neighs": {},
            "mutations": [],
        }
    )

    # Initial apply installs handle 0x1 while preserving sibling handle 0x2.
    res = run_helper(*extra, "--apply")
    assert res.returncode == 0, res.stderr
    state = read_state()
    assert [e["handle"] for e in state["filters"]["enp1s0f1np1"]["100"]] == ["0x1", "0x2"]
    assert [e["handle"] for e in state["filters"]["enp1s0f0np0"]["100"]] == ["0x1", "0x2"]

    # Verify succeeds with sibling handle 0x2 present.
    res = run_helper(*extra, "--verify")
    assert res.returncode == 0, res.stderr

    # Simulate a port bounce dropping handle 0x1 to not_in_hw; reapplication deletes only
    # owned handle 0x1 and reinstalls it, leaving handle 0x2 untouched.
    state["filters"]["enp1s0f1np1"]["100"][0]["offload"] = "not_in_hw"
    write_state(state)
    res = run_helper(*extra, "--apply")
    assert res.returncode == 0, res.stderr
    state = read_state()
    assert [e["handle"] for e in state["filters"]["enp1s0f1np1"]["100"]] == ["0x1", "0x2"]
    assert state["filters"]["enp1s0f1np1"]["100"][0]["offload"] == "in_hw"
    assert state["filters"]["enp1s0f1np1"]["100"][1] == sibling_ccw
    assert state["filters"]["enp1s0f0np0"]["100"][1] == sibling_cw

    # Teardown removes only handle 0x1; sibling handle 0x2 survives on both devices.
    res = run_helper(*extra, "--teardown")
    assert res.returncode == 0, res.stderr
    state = read_state()
    assert state["filters"]["enp1s0f1np1"]["100"] == [sibling_ccw]
    assert state["filters"]["enp1s0f0np0"]["100"] == [sibling_cw]


def test_conflicting_occupant_is_rejected_before_any_host_mutation(tmp_path: Path) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)
    # Foreign handle 0x1 on the second device (CW dev enp1s0f0np0).
    foreign_handle1 = {
        "proto": "ip",
        "kind": "flower",
        "handle": "0x1",
        "raw_body": [
            "  eth_type ipv4",
            "  ip_proto udp",
            "  dst_ip 10.50.0.1",
            "  dst_port 4791",
            "  skip_sw",
            "  in_hw in_hw_count 1",
        ],
    }
    initial = {
        "qdiscs": {"enp1s0f0np0": "clsact"},
        "filters": {"enp1s0f0np0": {"100": [foreign_handle1]}},
        "routes": {},
        "neighs": {},
        "mutations": [],
    }
    write_state(initial)

    for mode in ("--apply", "--teardown"):
        res = run_helper(mode)
        assert res.returncode != 0
        assert "conflicting tc ingress filter" in res.stderr
        assert read_state() == initial

    # Foreign classifier kind (u32) at pref 100 must also be rejected without mutation.
    foreign_u32 = {
        "proto": "ip",
        "kind": "u32",
        "handle": "0x800::800",
        "raw_body": ["  match 0a000001/ffffffff at 16"],
    }
    initial_u32 = {
        "qdiscs": {"enp1s0f1np1": "clsact"},
        "filters": {"enp1s0f1np1": {"100": [foreign_u32]}},
        "routes": {},
        "neighs": {},
        "mutations": [],
    }
    write_state(initial_u32)
    for mode in ("--apply", "--teardown"):
        res = run_helper(mode)
        assert res.returncode != 0
        assert "conflicting tc ingress classifier" in res.stderr
        assert read_state() == initial_u32


def test_verify_rejects_address_prefix_collision_broad_prefix_and_split_handles(
    tmp_path: Path,
) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)
    assert run_helper("--apply").returncode == 0
    assert run_helper("--verify").returncode == 0
    good_state = read_state()

    # 1. Address-prefix collision: expected 10.1.0.1 on enp1s0f0np0, actual rule matches 10.1.0.10.
    bad_ip = json.loads(json.dumps(good_state))
    bad_ip["filters"]["enp1s0f0np0"]["100"][0]["dst_ip"] = "10.1.0.10/32"
    write_state(bad_ip)
    res = run_helper("--verify")
    assert res.returncode != 0
    assert "10.1.0.1/32" in res.stderr

    # 2. Broader prefix (/24 instead of /32) must fail verification.
    bad_prefix = json.loads(json.dumps(good_state))
    bad_prefix["filters"]["enp1s0f0np0"]["100"][0]["dst_ip"] = "10.1.0.1/24"
    write_state(bad_prefix)
    res = run_helper("--verify")
    assert res.returncode != 0
    assert "10.1.0.1/32" in res.stderr

    # 3. Multi-handle split attributes: handle 0x1 has wrong dst_ip and not_in_hw, while handle 0x2
    # carries the expected dst_ip and in_hw. Verification must inspect handle 0x1 alone and fail.
    split_handles = json.loads(json.dumps(good_state))
    valid_cw_rule = json.loads(json.dumps(good_state["filters"]["enp1s0f0np0"]["100"][0]))
    valid_cw_rule["handle"] = "0x2"
    split_handles["filters"]["enp1s0f0np0"]["100"][0]["dst_ip"] = "10.1.0.10/32"
    split_handles["filters"]["enp1s0f0np0"]["100"][0]["offload"] = "not_in_hw"
    split_handles["filters"]["enp1s0f0np0"]["100"].append(valid_cw_rule)
    write_state(split_handles)
    res = run_helper("--verify")
    assert res.returncode != 0
    assert "handle 0x1" in res.stderr


def test_identical_handle_in_other_chain_cannot_authorize_or_be_deleted(tmp_path: Path) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)
    # Apply once to obtain the exact valid hairpin rule objects for both devices.
    assert run_helper("--apply").returncode == 0
    applied = read_state()
    valid_ccw_in_chain1 = json.loads(json.dumps(applied["filters"]["enp1s0f1np1"]["100"][0]))
    valid_ccw_in_chain1["chain"] = 1
    valid_cw_in_chain1 = json.loads(json.dumps(applied["filters"]["enp1s0f0np0"]["100"][0]))
    valid_cw_in_chain1["chain"] = 1

    # Place a foreign flower handle 0x1 in chain 0 alongside a hairpin-matching handle 0x1
    # in chain 1 at the same priority. Neither --apply, --teardown, nor --verify may treat
    # chain 1's rule as authorizing chain 0.
    foreign_chain0 = {
        "chain": 0,
        "proto": "ip",
        "kind": "flower",
        "handle": "0x1",
        "raw_body": [
            "  eth_type ipv4",
            "  ip_proto udp",
            "  dst_ip 10.50.0.1",
            "  dst_port 4791",
            "  skip_sw",
            "  in_hw in_hw_count 1",
        ],
    }
    mixed_chains = {
        "qdiscs": {"enp1s0f1np1": "clsact", "enp1s0f0np0": "clsact"},
        "filters": {
            "enp1s0f1np1": {"100": [foreign_chain0, valid_ccw_in_chain1]},
            "enp1s0f0np0": {"100": [valid_cw_in_chain1]},
        },
        "routes": applied["routes"],
        "neighs": applied["neighs"],
        "mutations": [],
    }
    write_state(mixed_chains)
    for mode in ("--apply", "--teardown"):
        res = run_helper(mode)
        assert res.returncode != 0, f"{mode} unexpectedly succeeded: {res.stdout}"
        assert "conflicting tc ingress filter" in res.stderr
        assert read_state() == mixed_chains

    res = run_helper("--verify")
    assert res.returncode != 0

    # When chain 0 is empty and chain 1 carries handle 0x1 at the same priority, --apply
    # installs into chain 0 without disturbing chain 1, --verify passes, and --teardown
    # removes only chain 0 while leaving chain 1 intact.
    chain1_only = {
        "qdiscs": {"enp1s0f1np1": "clsact", "enp1s0f0np0": "clsact"},
        "filters": {
            "enp1s0f1np1": {"100": [valid_ccw_in_chain1]},
            "enp1s0f0np0": {"100": [valid_cw_in_chain1]},
        },
        "routes": {},
        "neighs": {},
        "mutations": [],
    }
    write_state(chain1_only)
    assert run_helper("--verify").returncode != 0
    res = run_helper("--apply")
    assert res.returncode == 0, res.stderr
    assert run_helper("--verify").returncode == 0
    state = read_state()
    assert [(e["chain"], e["handle"]) for e in state["filters"]["enp1s0f1np1"]["100"]] == [
        (0, "0x1"),
        (1, "0x1"),
    ]
    res = run_helper("--teardown")
    assert res.returncode == 0, res.stderr
    state = read_state()
    assert state["filters"]["enp1s0f1np1"]["100"] == [valid_ccw_in_chain1]
    assert state["filters"]["enp1s0f0np0"]["100"] == [valid_cw_in_chain1]


def test_preserves_preexisting_routes_and_neighbors_and_rejects_mac_conflict(
    tmp_path: Path,
) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)
    # For rank 1, opposite rank is 3:
    #   R0: 10.3.0.2 via enp1s0f0np0 lladdr aa:bb:cc:dd:02:03
    #   R1: 10.4.1.1 via enP2p1s0f1np1 lladdr aa:bb:cc:dd:00:02
    # 1. Pre-existing permanent neighbor with a different MAC: --apply must fail before any
    #    mutation, and --teardown before --apply must leave it untouched.
    conflicting_neigh = {
        "qdiscs": {},
        "filters": {},
        "routes": {"10.3.0.2": "enp1s0f0np0"},
        "neighs": {
            "enp1s0f0np0:10.3.0.2": {"lladdr": "de:ad:be:ef:00:99", "nud": "PERMANENT"},
        },
        "mutations": [],
    }
    write_state(conflicting_neigh)
    res = run_helper("--teardown")
    assert res.returncode == 0, res.stderr
    assert read_state() == conflicting_neigh

    res = run_helper("--apply")
    assert res.returncode != 0
    assert "conflicting PERMANENT neighbor" in res.stderr
    assert read_state() == conflicting_neigh

    # 2. Pre-existing conflicting route (via gateway) must also be rejected before any mutation.
    conflicting_route = {
        "qdiscs": {},
        "filters": {},
        "routes": {"10.3.0.2": {"dev": "enp1s0f0np0", "via": "10.2.0.254"}},
        "neighs": {},
        "mutations": [],
    }
    write_state(conflicting_route)
    res = run_helper("--apply")
    assert res.returncode != 0
    assert "conflicting route" in res.stderr
    assert read_state() == conflicting_route

    # 3. Pre-existing matching route + permanent neighbor on Rail 0 alongside a dynamic STALE
    #    neighbor on Rail 1:
    #    - --teardown before --apply must preserve all pre-existing entries with zero mutations;
    #    - --apply must keep Rail 0 as pre-existing (unowned), replace Rail 1's dynamic entry
    #      and create Rail 1's route as owned;
    #    - re-running --apply must preserve ownership;
    #    - --teardown must remove only helper-owned Rail 1 route/neighbor and tc filters,
    #      preserving the pre-existing Rail 0 route and permanent neighbor.
    preexisting = {
        "qdiscs": {},
        "filters": {},
        "routes": {"10.3.0.2": "enp1s0f0np0"},
        "neighs": {
            "enp1s0f0np0:10.3.0.2": {"lladdr": "aa:bb:cc:dd:02:03", "nud": "PERMANENT"},
            "enP2p1s0f1np1:10.4.1.1": {"lladdr": "11:22:33:44:55:66", "nud": "STALE"},
        },
        "mutations": [],
    }
    write_state(preexisting)
    res = run_helper("--teardown")
    assert res.returncode == 0, res.stderr
    assert read_state() == preexisting

    res = run_helper("--apply")
    assert res.returncode == 0, res.stderr
    assert run_helper("--verify").returncode == 0
    # Re-apply (e.g. after port bounce) must preserve the initial ownership record.
    res = run_helper("--apply")
    assert res.returncode == 0, res.stderr

    res = run_helper("--teardown")
    assert res.returncode == 0, res.stderr
    state = read_state()
    assert all(not prefs for prefs in state["filters"].values())
    assert state["routes"] == {"10.3.0.2": "enp1s0f0np0"}
    assert state["neighs"] == {
        "enp1s0f0np0:10.3.0.2": {"lladdr": "aa:bb:cc:dd:02:03", "nud": "PERMANENT"}
    }


def test_narrower_operator_filter_and_unexpected_actions_are_preserved(tmp_path: Path) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)

    # Plain-IP rule with all expected match keys, pedit rewrites, and mirred redirect,
    # PLUS an extra operator-owned `src_ip` restriction. Must not be classified as owned.
    narrower_plain_ip = {
        "chain": 0,
        "proto": "ip",
        "kind": "flower",
        "handle": "0x1",
        "raw_body": [
            "  eth_type ipv4",
            "  ip_proto udp",
            "  src_ip 10.1.0.99",
            "  dst_ip 10.2.0.2",
            "  dst_port 4791",
            "  skip_sw",
            "  in_hw in_hw_count 1",
            "        action order 1: pedit action pipe keys 4",
            "         key #0  at eth+0: val aabbccdd mask 00000000",
            "         key #1  at eth+4: val 02030000 mask 0000ffff",
            "         key #2  at eth+4: val 0000aabb mask ffff0000",
            "         key #3  at eth+8: val ccdd0101 mask 00000000",
            "        action order 2: mirred (Egress Redirect to device enp1s0f0np0) stolen",
        ],
    }
    # Same rule with an extra trailing action (order 3).
    extra_action_rule = {
        "chain": 0,
        "proto": "ip",
        "kind": "flower",
        "handle": "0x1",
        "raw_body": [
            "  eth_type ipv4",
            "  ip_proto udp",
            "  dst_ip 10.2.0.2",
            "  dst_port 4791",
            "  skip_sw",
            "  in_hw in_hw_count 1",
            "        action order 1: pedit action pipe keys 4",
            "         key #0  at eth+0: val aabbccdd mask 00000000",
            "         key #1  at eth+4: val 02030000 mask 0000ffff",
            "         key #2  at eth+4: val 0000aabb mask ffff0000",
            "         key #3  at eth+8: val ccdd0101 mask 00000000",
            "        action order 2: mirred (Egress Redirect to device enp1s0f0np0) stolen",
            "        action order 3: gact action pass",
        ],
    }
    # Same actions in reversed order (mirred before pedit).
    reordered_action_rule = {
        "chain": 0,
        "proto": "ip",
        "kind": "flower",
        "handle": "0x1",
        "raw_body": [
            "  eth_type ipv4",
            "  ip_proto udp",
            "  dst_ip 10.2.0.2",
            "  dst_port 4791",
            "  skip_sw",
            "  in_hw in_hw_count 1",
            "        action order 1: mirred (Egress Redirect to device enp1s0f0np0) pipe",
            "        action order 2: pedit action pipe keys 4",
            "         key #0  at eth+0: val aabbccdd mask 00000000",
            "         key #1  at eth+4: val 02030000 mask 0000ffff",
            "         key #2  at eth+4: val 0000aabb mask ffff0000",
            "         key #3  at eth+8: val ccdd0101 mask 00000000",
        ],
    }

    for rule in (narrower_plain_ip, extra_action_rule, reordered_action_rule):
        initial = {
            "qdiscs": {"enp1s0f1np1": "clsact"},
            "filters": {"enp1s0f1np1": {"100": [rule]}},
            "routes": {},
            "neighs": {},
            "mutations": [],
        }
        write_state(initial)
        for mode in ("--teardown", "--apply"):
            res = run_helper(mode)
            assert res.returncode != 0, f"{mode} unexpectedly succeeded: {res.stdout}"
            assert "conflicting tc ingress filter" in res.stderr
            assert read_state() == initial
        assert run_helper("--verify").returncode != 0

    # Tagged Ethertype rule with an extra `src_mac` match must also be preserved.
    narrower_tagged = {
        "chain": 0,
        "proto": "0x88b5",
        "kind": "flower",
        "handle": "0x1",
        "raw_body": [
            "  eth_type 88b5",
            "  dst_mac aa:bb:cc:dd:01:03",
            "  src_mac 11:22:33:44:55:66",
            "  skip_sw",
            "  in_hw in_hw_count 1",
            "        action order 1: pedit action pipe keys 5",
            "         key #0  at eth+12: val 08000000 mask 0000ffff",
            "         key #1  at eth+0: val aabbccdd mask 00000000",
            "         key #2  at eth+4: val 02030000 mask 0000ffff",
            "         key #3  at eth+4: val 0000aabb mask ffff0000",
            "         key #4  at eth+8: val ccdd0101 mask 00000000",
            "        action order 2: mirred (Egress Redirect to device enp1s0f0np0) stolen",
        ],
    }
    initial_tagged = {
        "qdiscs": {"enp1s0f1np1": "clsact"},
        "filters": {"enp1s0f1np1": {"100": [narrower_tagged]}},
        "routes": {},
        "neighs": {},
        "mutations": [],
    }
    write_state(initial_tagged)
    for mode in ("--teardown", "--apply"):
        res = run_helper("--transit-ethertype", "0x88b5", mode)
        assert res.returncode != 0
        assert "conflicting tc ingress filter" in res.stderr
        assert read_state() == initial_tagged


def test_reconfigured_rank_sharing_state_file_cannot_transfer_ownership(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in [("tc", MOCK_TC), ("ip", MOCK_IP)]:
        tool = bin_dir / name
        tool.write_text(body, encoding="utf-8")
        tool.chmod(tool.stat().st_mode | stat.S_IXUSR)

    config_a = tmp_path / "ring4_a.env"
    _write_ring4_config(config_a)
    config_b = tmp_path / "ring4_b.env"
    config_b.write_text(
        config_a.read_text(encoding="utf-8")
        .replace("enp1s0f0np0", "enp9s0f0np0")
        .replace("enP2p1s0f0np0", "enP9p1s0f0np0")
        .replace("enp1s0f1np1", "enp9s0f1np1")
        .replace("enP2p1s0f1np1", "enP9p1s0f1np1")
        .replace("10.1.", "10.11.")
        .replace("10.2.", "10.12.")
        .replace("10.3.", "10.13.")
        .replace("10.4.", "10.14."),
        encoding="utf-8",
    )

    state_path = tmp_path / "state.json"
    ownership_path = tmp_path / "rank1.state"

    def run_with(cfg: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        env["MOCK_NET_STATE"] = str(state_path)
        return subprocess.run(
            [
                "bash",
                str(SCRIPT),
                "--config",
                str(cfg),
                "--rank",
                "1",
                "--state-file",
                str(ownership_path),
                *extra_args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    # Pre-existing operator routes & permanent neighbors on Config B's interfaces.
    preexisting_b_routes = {
        "10.13.0.2": "enp9s0f0np0",
        "10.14.1.1": "enP9p1s0f1np1",
    }
    preexisting_b_neighs = {
        "enp9s0f0np0:10.13.0.2": {"lladdr": "aa:bb:cc:dd:02:03", "nud": "PERMANENT"},
        "enP9p1s0f1np1:10.14.1.1": {"lladdr": "aa:bb:cc:dd:00:02", "nud": "PERMANENT"},
    }
    state_path.write_text(
        json.dumps(
            {
                "qdiscs": {},
                "filters": {},
                "routes": dict(preexisting_b_routes),
                "neighs": dict(preexisting_b_neighs),
                "mutations": [],
            }
        ),
        encoding="utf-8",
    )

    # Apply Config A: creates Config A's routes/neighbors and writes rank1.state.
    res = run_with(config_a, "--apply")
    assert res.returncode == 0, res.stderr
    assert ownership_path.exists()
    after_apply_a = json.loads(state_path.read_text(encoding="utf-8"))
    saved_state_text = ownership_path.read_text(encoding="utf-8")

    # Running --teardown or --apply with Config B sharing the same rank & state file must fail
    # before any mutation, preserving Config B's pre-existing entries, Config A's entries, and state.
    for mode in ("--teardown", "--apply"):
        res = run_with(config_b, mode)
        assert res.returncode != 0, f"{mode} unexpectedly succeeded with mismatched config"
        assert "different rank 1 configuration" in res.stderr
        assert json.loads(state_path.read_text(encoding="utf-8")) == after_apply_a
        assert ownership_path.read_text(encoding="utf-8") == saved_state_text

    # Running --teardown with the matching Config A cleans up ONLY Config A's owned entries and
    # removes the state file, leaving Config B's pre-existing entries intact.
    res = run_with(config_a, "--teardown")
    assert res.returncode == 0, res.stderr
    assert not ownership_path.exists()
    final_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert final_state["routes"] == preexisting_b_routes
    assert final_state["neighs"] == preexisting_b_neighs
    assert all(not prefs for prefs in final_state["filters"].values())

    # A legacy boolean-only v1 state file must also be rejected before any mutation.
    ownership_path.write_text(
        "OWNED_R0_ROUTE=1\nOWNED_R0_NEIGH=1\nOWNED_R1_ROUTE=1\nOWNED_R1_NEIGH=1\n",
        encoding="utf-8",
    )
    snapshot = json.loads(state_path.read_text(encoding="utf-8"))
    for mode in ("--teardown", "--apply"):
        res = run_with(config_b, mode)
        assert res.returncode != 0
        assert "legacy format" in res.stderr
        assert json.loads(state_path.read_text(encoding="utf-8")) == snapshot


def test_partial_apply_and_teardown_failures_preserve_ownership(tmp_path: Path) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)
    ownership_path = tmp_path / "hairpin.state"

    # 1. Partial --apply failure on the second operation (`ip neigh replace` for R0):
    #    R0 route succeeds and must be journaled immediately so teardown cleans it up.
    write_state(
        {
            "qdiscs": {},
            "filters": {},
            "routes": {},
            "neighs": {},
            "mutations": [],
            "fail_ip_ops": [["neigh", "replace", "10.3.0.2"]],
        }
    )
    res = run_helper("--apply")
    assert res.returncode != 0
    state = read_state()
    assert state["routes"] == {"10.3.0.2": "enp1s0f0np0"}
    assert state["neighs"] == {}
    assert ownership_path.exists()
    state_text = ownership_path.read_text(encoding="utf-8")
    assert "OWNED_R0_ROUTE=10.3.0.2 enp1s0f0np0" in state_text
    assert "OWNED_R0_NEIGH=\n" in state_text

    # Clearing the failure and retrying --apply must retain ownership of the already-created R0
    # route so subsequent --teardown removes all four helper-created entries.
    state["fail_ip_ops"] = []
    write_state(state)
    res = run_helper("--apply")
    assert res.returncode == 0, res.stderr
    assert run_helper("--verify").returncode == 0

    # 2. Partial --teardown failure on one deletion (`ip route del` for R0):
    #    --teardown must exit non-zero, delete the other entries, and retain ONLY the failed
    #    route in the ownership state file until a retry succeeds.
    state = read_state()
    state["fail_ip_ops"] = [["route", "del", "10.3.0.2/32"]]
    write_state(state)
    res = run_helper("--teardown")
    assert res.returncode != 0
    assert "TEARDOWN INCOMPLETE" in res.stderr
    state = read_state()
    assert state["routes"] == {"10.3.0.2": "enp1s0f0np0"}
    assert state["neighs"] == {}
    assert all(not prefs for prefs in state["filters"].values())
    assert ownership_path.exists()
    remaining_text = ownership_path.read_text(encoding="utf-8")
    assert "OWNED_R0_ROUTE=10.3.0.2 enp1s0f0np0" in remaining_text
    assert "OWNED_R0_NEIGH=\n" in remaining_text
    assert "OWNED_R1_ROUTE=\n" in remaining_text
    assert "OWNED_R1_NEIGH=\n" in remaining_text

    # Clearing the failure and re-running --teardown removes the remaining route and state file.
    state["fail_ip_ops"] = []
    write_state(state)
    res = run_helper("--teardown")
    assert res.returncode == 0, res.stderr
    state = read_state()
    assert state["routes"] == {}
    assert state["neighs"] == {}
    assert not ownership_path.exists()


def test_verify_rejects_gateway_route_and_missing_exact_host_route(tmp_path: Path) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)
    assert run_helper("--apply").returncode == 0
    assert run_helper("--verify").returncode == 0
    good_state = read_state()

    # 1. Route to opposite peer via a gateway on the expected egress device must fail --verify.
    via_gateway = json.loads(json.dumps(good_state))
    via_gateway["routes"]["10.3.0.2"] = {"dev": "enp1s0f0np0", "via": "10.2.0.254"}
    write_state(via_gateway)
    res = run_helper("--verify")
    assert res.returncode != 0
    assert "conflicting route" in res.stderr

    # 2. Exact direct /32 exists, but `ip route get` selects a gateway route (e.g. policy rule).
    policy_gateway = json.loads(json.dumps(good_state))
    policy_gateway["route_get"] = {
        "10.3.0.2": "10.3.0.2 via 10.2.0.254 dev enp1s0f0np0 src 10.0.0.1 uid 0"
    }
    write_state(policy_gateway)
    res = run_helper("--verify")
    assert res.returncode != 0
    assert "without a gateway" in res.stderr

    # 3. Missing exact /32 host route even though `ip route get` falls back to a direct device.
    missing_exact = json.loads(json.dumps(good_state))
    missing_exact["routes"].pop("10.3.0.2")
    missing_exact["route_get"] = {
        "10.3.0.2": "10.3.0.2 dev enp1s0f0np0 src 10.0.0.1 uid 0"
    }
    write_state(missing_exact)
    res = run_helper("--verify")
    assert res.returncode != 0
    assert "missing exact direct host route" in res.stderr
