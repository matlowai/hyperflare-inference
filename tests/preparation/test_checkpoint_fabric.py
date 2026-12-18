# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The checkpoint fabric helper discovers the RoCE devices its host's configuration selects."""

import sys

from ignition.cli import environment
from ignition.preparation.checkpoint_fabric import FabricTransport


def test_fabric_transport_sends_the_host_device_selection_to_its_helper(tmp_path, monkeypatch):
    # A stand-in helper that returns its configuration line as its endpoint and exits when its
    # standard input closes, as the native helper does.
    helper = tmp_path / "flare"
    helper.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write(sys.stdin.readline())\n"
                      "sys.stdout.flush()\nsys.stdin.read()\n")
    helper.chmod(0o755)
    monkeypatch.setattr("ignition.cli.runtime.binary", lambda: helper)

    for selected in ((), ("rocep1s0f1", "roceP2p1s0f1")):
        monkeypatch.setattr(environment, "_roce_devices", selected)
        transport = FabricTransport(1, 4, ring=True, streams=8)
        try:
            assert transport.endpoint == {"rank": 1, "world": 4, "ring": True, "chain": False, "streams": 8,
                                          "source_port": 0, "devices": list(selected)}
        finally:
            transport.close()
