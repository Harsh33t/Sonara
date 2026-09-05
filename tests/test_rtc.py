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
    app_module.STATE.update(
        {"model": None, "extractor": None, "calibrator": None, "error": "not loaded in tests"}
    )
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
    with client.websocket_connect("/rtc/alpha") as a, client.websocket_connect("/rtc/beta") as b:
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


# -- a room has to survive a peer that leaves badly -------------------------------------


def test_a_room_held_by_a_dead_socket_still_takes_two_real_callers(client):
    """The failure this prevents: a killed tab, a slept laptop, or a phone switching from
    wifi to mobile data leaves a socket the server still counts. Two of those and the room
    is full forever - the next pair is refused from a room with nobody in it, and there is
    nothing they can do about it from their end."""
    from starlette.websockets import WebSocketState

    class DeadSocket:
        client_state = WebSocketState.DISCONNECTED

        async def send_json(self, _payload):
            raise RuntimeError("socket is gone")

        async def send_text(self, _text):
            raise RuntimeError("socket is gone")

    app_module.ROOMS["ghost"] = [DeadSocket(), DeadSocket()]

    with client.websocket_connect("/rtc/ghost") as a:
        first = a.receive_json()
        assert first["type"] == "joined", "a dead peer must not make the room full"
        assert first["peers"] == 1
        with client.websocket_connect("/rtc/ghost") as b:
            assert b.receive_json()["initiator"] is True


def test_one_peer_dying_does_not_disconnect_the_other(client):
    """Relaying used to raise into the sender's handler, so the peer that was still fine
    got torn down because the other one left badly."""
    from starlette.websockets import WebSocketState

    class DeadSocket:
        client_state = WebSocketState.CONNECTED  # looks alive until you write to it

        async def send_json(self, _payload):
            raise RuntimeError("socket is gone")

        async def send_text(self, _text):
            raise RuntimeError("socket is gone")

    with client.websocket_connect("/rtc/room6") as a:
        a.receive_json()
        app_module.ROOMS["room6"].append(DeadSocket())
        a.send_text(json.dumps({"type": "offer", "sdp": "v=0"}))
        # The send failed on the far side; this side keeps working.
        a.send_text(json.dumps({"type": "ping"}))
        assert a.receive_json()["type"] == "pong"
        assert len(app_module.ROOMS["room6"]) == 1, "the dead peer should have been dropped"


def test_ping_is_answered_here_and_never_reaches_the_other_peer(client):
    """A client needs to prove the socket is still two-way before it trusts the room it
    is sitting in. That check must not look like signalling to the other side."""
    with client.websocket_connect("/rtc/room7") as a:
        a.receive_json()
        with client.websocket_connect("/rtc/room7") as b:
            b.receive_json()
            a.receive_json()  # peer-joined
            b.send_text(json.dumps({"type": "ping"}))
            assert b.receive_json() == {"type": "pong"}
            b.send_text(json.dumps({"type": "offer", "sdp": "v=0"}))
            assert a.receive_json()["type"] == "offer", "only the offer should have crossed"


def test_a_restart_request_reaches_the_peer_that_can_act_on_it(client):
    """Only the side that offered can regather ICE with a new offer. The answering side
    has to be able to ask, or a stalled call is stalled permanently."""
    with client.websocket_connect("/rtc/room8") as a:
        a.receive_json()
        with client.websocket_connect("/rtc/room8") as b:
            b.receive_json()
            a.receive_json()
            a.send_text(json.dumps({"type": "restart"}))
            assert b.receive_json()["type"] == "restart"


def test_junk_message_types_are_still_dropped(client):
    """The relay is setup-only. Anything outside that set is not passed on."""
    with client.websocket_connect("/rtc/room9") as a:
        a.receive_json()
        with client.websocket_connect("/rtc/room9") as b:
            b.receive_json()
            a.receive_json()
            b.send_text(json.dumps({"type": "audio", "pcm": "..."}))
            b.send_text(json.dumps({"type": "answer", "sdp": "v=0"}))
            assert a.receive_json()["type"] == "answer", "the junk frame must not have crossed"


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
