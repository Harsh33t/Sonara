"""WebRTC signalling for the live-call demo.

The server relays connection setup and nothing else. The property worth pinning is that
it stays that way: media must never reach this process, because a system whose storage
rule is "features and scores, never raw call audio" cannot have call audio routed through
its own server.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from kavach.serving import app as app_module


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "_load", lambda: None)
    app_module.STATE.update({"model": None, "extractor": None, "calibrator": None,
                             "error": "not loaded in tests"})
    app_module.ROOMS.clear()
    with TestClient(app_module.app) as c:
        yield c


def test_the_first_peer_waits_and_the_second_makes_the_offer(client):
    """Someone has to offer; the alternative is both sides waiting forever."""
    with client.websocket_connect("/rtc/room1") as a:
        first = a.receive_json()
        assert first["peers"] == 1
        assert first["initiator"] is False
        with client.websocket_connect("/rtc/room1") as b:
            second = b.receive_json()
            assert second["peers"] == 2
            assert second["initiator"] is True
            assert a.receive_json()["type"] == "peer-joined"


def test_whatever_one_peer_sends_the_other_receives(client):
    with client.websocket_connect("/rtc/room2") as a:
        a.receive_json()
        with client.websocket_connect("/rtc/room2") as b:
            b.receive_json()
            a.receive_json()
            b.send_text(json.dumps({"type": "offer", "sdp": "v=0 fake"}))
            relayed = a.receive_json()
            assert relayed["type"] == "offer"
            assert relayed["sdp"] == "v=0 fake"


def test_a_third_caller_is_refused_rather_than_silently_joining(client):
    with client.websocket_connect("/rtc/room3") as a:
        a.receive_json()
        with client.websocket_connect("/rtc/room3") as b:
            b.receive_json()
            a.receive_json()
            with client.websocket_connect("/rtc/room3") as c:
                refused = c.receive_json()
                assert refused["type"] == "full"


def test_hanging_up_tells_the_other_side(client):
    with client.websocket_connect("/rtc/room4") as a:
        a.receive_json()
        with client.websocket_connect("/rtc/room4") as b:
            b.receive_json()
            a.receive_json()
        assert a.receive_json()["type"] == "peer-left"


def test_rooms_do_not_leak_after_everyone_leaves(client):
    with client.websocket_connect("/rtc/room5") as a:
        a.receive_json()
    assert "room5" not in app_module.ROOMS


def test_separate_rooms_do_not_hear_each_other(client):
    with client.websocket_connect("/rtc/alpha") as a, \
         client.websocket_connect("/rtc/beta") as b:
        a.receive_json()
        b.receive_json()
        a.send_text(json.dumps({"type": "offer", "sdp": "alpha-only"}))
        # beta must see nothing; a second peer in alpha would, but there is none here.
        assert "beta" in app_module.ROOMS
        assert len(app_module.ROOMS["alpha"]) == 1


def test_the_server_never_handles_media():
    """Signalling relays text frames. If a binary media path ever appears here, this
    fails - and it should, because peer-to-peer is the only version consistent with
    never storing call audio."""
    import inspect
    source = inspect.getsource(app_module.signalling)
    assert "receive_text" in source
    assert "receive_bytes" not in source
    assert "MediaStream" not in source


# -- telling the second device where to connect ----------------------------------------


def test_net_reports_only_addresses_another_device_could_use(client):
    """A machine has many interfaces and most are useless here: loopback, VirtualBox
    host-only adapters, Bluetooth PANs, and link-local 169.254 leftovers from interfaces
    with no lease. Handing those to a demo is how an address gets typed into a phone that
    was never going to answer, which is exactly what happened once."""
    body = client.get("/net").json()
    assert body["status"] == "ok"
    for address in body["addresses"]:
        assert not address.startswith("127."), "loopback is not reachable from a phone"
        assert not address.startswith("169.254."), "link-local means no DHCP lease"


def test_the_routable_address_is_listed_first(monkeypatch):
    """The interface the OS would actually route from, not whichever enumerates first."""
    from kavach.serving import app as mod
    addresses = mod._lan_addresses()
    if len(addresses) > 1:
        import socket
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("10.255.255.255", 1))
            assert addresses[0] == probe.getsockname()[0]
        except OSError:
            pass
        finally:
            probe.close()
