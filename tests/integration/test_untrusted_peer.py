"""An untrusted peer cannot run code through the TCP links or the cloud link.

Each test plays a peer that sends a crafted pickle instead of a HERMES
message: to a mule's RF port before and after registering, to a cluster's
dock port, to a device or mule from a fake server, and to the cluster from a
fake Tier-3. The crafted payload calls ``_record_call`` of this module; before
the fix every one of these ran it in the receiving process. Now the frame is
refused, the connection it came on is dropped, and the link keeps serving
real peers.
"""

from __future__ import annotations

import http.server
import pickle
import socket
import socketserver
import threading
import time

import numpy as np
import pytest

from hermes.transport import (
    CloudLinkError,
    HTTPCloudLink,
    MockTier3Server,
    TCPDockLinkClient,
    TCPDockLinkServer,
    TCPRFLinkClient,
    TCPRFLinkServer,
)
from hermes.transport.tcp_rf_link import _DeviceRegistrationMessage
from hermes.transport.wire import recv_message, send_message
from hermes.types import DeviceID, GeneratorRefinement, MuleID

_CALLS: list = []


def _record_call(*args):
    """Stands in for an attacker's callable: records that it ran."""
    _CALLS.append(args)
    return "ran"


class _Payload:
    def __reduce__(self):
        return (_record_call, ("payload ran",))


@pytest.fixture(autouse=True)
def _clear_calls():
    _CALLS.clear()
    yield
    _CALLS.clear()


def _wait_closed(sock: socket.socket, timeout: float = 2.0) -> bool:
    """True once the peer has closed ``sock``; False if it is still open after ``timeout``."""
    sock.settimeout(timeout)
    try:
        return sock.recv(1) == b""
    except socket.timeout:
        return False
    except OSError:  # reset by the peer
        return True


def _wait_until(pred, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


# --------------------------------------------------------------------------- #
# RF link: the mule's server
# --------------------------------------------------------------------------- #

def test_rf_server_refuses_a_crafted_first_frame_and_keeps_serving():
    server = TCPRFLinkServer(host="127.0.0.1", port=0)
    server.start()
    raw = socket.create_connection((server.host, server.port), timeout=2.0)
    client = None
    try:
        send_message(raw, _Payload())
        assert _wait_closed(raw), "the mule kept the connection of a crafted frame"
        assert _CALLS == [], "a crafted first frame ran code in the mule"
        client = TCPRFLinkClient(device_id=DeviceID("d0"), host=server.host, port=server.port)
        assert server.wait_for_devices([DeviceID("d0")], timeout=2.0)
        assert server.last_accept_error is None
    finally:
        raw.close()
        if client is not None:
            client.close()
        server.close()


def test_rf_server_drops_a_registered_device_that_sends_a_crafted_frame():
    server = TCPRFLinkServer(host="127.0.0.1", port=0)
    server.start()
    raw = socket.create_connection((server.host, server.port), timeout=2.0)
    try:
        send_message(raw, _DeviceRegistrationMessage(device_id=DeviceID("d1")))
        assert server.wait_for_devices([DeviceID("d1")], timeout=2.0)
        send_message(raw, _Payload())
        assert _wait_closed(raw), "the mule kept a device that sent a crafted frame"
        assert _CALLS == [], "a registered device's crafted frame ran code in the mule"
        assert _wait_until(lambda: not server.wait_for_devices([DeviceID("d1")], timeout=0.0))
    finally:
        raw.close()
        server.close()


# --------------------------------------------------------------------------- #
# RF link: the device's client
# --------------------------------------------------------------------------- #

def test_rf_client_refuses_a_crafted_frame_from_its_mule():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    client = None
    conn = None
    try:
        client = TCPRFLinkClient(
            device_id=DeviceID("d0"), host="127.0.0.1", port=listener.getsockname()[1],
        )
        conn, _ = listener.accept()
        reg = recv_message(conn, timeout=2.0)
        assert isinstance(reg, _DeviceRegistrationMessage)
        send_message(conn, _Payload())
        assert _wait_until(lambda: not client.connected), "the device kept the link"
        assert _CALLS == [], "a crafted frame from the mule side ran code in the device"
    finally:
        if client is not None:
            client.close()
        if conn is not None:
            conn.close()
        listener.close()


# --------------------------------------------------------------------------- #
# Dock link: the cluster's server and the mule's client
# --------------------------------------------------------------------------- #

def test_dock_server_refuses_a_crafted_first_frame_and_keeps_serving():
    server = TCPDockLinkServer(host="127.0.0.1", port=0)
    server.start()
    raw = socket.create_connection((server.host, server.port), timeout=2.0)
    client = None
    try:
        send_message(raw, _Payload())
        assert _wait_closed(raw), "the cluster kept the connection of a crafted frame"
        assert _CALLS == [], "a crafted first frame ran code in the cluster"
        client = TCPDockLinkClient(mule_id=MuleID("m0"), host=server.host, port=server.port)
        assert server.wait_for_mules([MuleID("m0")], timeout=2.0)
    finally:
        raw.close()
        if client is not None:
            client.close()
        server.close()


def test_dock_client_refuses_a_crafted_frame_from_its_cluster():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    client = None
    conn = None
    try:
        client = TCPDockLinkClient(
            mule_id=MuleID("m0"), host="127.0.0.1", port=listener.getsockname()[1],
        )
        conn, _ = listener.accept()
        recv_message(conn, timeout=2.0)  # the mule's registration
        send_message(conn, _Payload())
        assert _wait_until(lambda: not client.is_available()), "the mule kept the dock link"
        assert _CALLS == [], "a crafted frame from the cluster side ran code in the mule"
    finally:
        if client is not None:
            client.close()
        if conn is not None:
            conn.close()
        listener.close()


# --------------------------------------------------------------------------- #
# Cloud link
# --------------------------------------------------------------------------- #

class _CraftedTier3:
    """A Tier-3 endpoint that answers every refinement poll with a crafted pickle."""

    def __init__(self) -> None:
        body = pickle.dumps(_Payload(), protocol=pickle.HIGHEST_PROTOCOL)

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # noqa: N802
                pass

            def do_GET(self) -> None:  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def test_cloud_link_refuses_a_crafted_refinement():
    tier3 = _CraftedTier3()
    link = HTTPCloudLink(base_url=tier3.url)
    try:
        with pytest.raises(CloudLinkError):
            link.poll_refinement("cluster-A", timeout_s=2.0)
        assert _CALLS == [], "a crafted refinement ran code in the cluster"
    finally:
        link.close()
        tier3.stop()


def test_cloud_link_still_folds_a_real_refinement():
    srv = MockTier3Server()
    srv.start()
    link = HTTPCloudLink(base_url=srv.url)
    try:
        srv.queue_refinement(GeneratorRefinement(
            refinement_round=2, theta_gen=[np.full((3,), 1.5, np.float32)], notes="n",
        ))
        got = link.poll_refinement("cluster-A", timeout_s=2.0)
        assert isinstance(got, GeneratorRefinement)
        assert got.refinement_round == 2
        np.testing.assert_array_equal(got.theta_gen[0], np.full((3,), 1.5, np.float32))
    finally:
        link.close()
        srv.stop()


def test_mock_tier3_refuses_a_crafted_partial():
    import urllib.error
    import urllib.request

    srv = MockTier3Server()
    srv.start()
    try:
        req = urllib.request.Request(
            f"{srv.url}/partials",
            data=pickle.dumps(_Payload(), protocol=pickle.HIGHEST_PROTOCOL),
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req, timeout=2.0)
        assert err.value.code == 400
        assert _CALLS == [], "a crafted partial ran code in the Tier-3 mock"
        assert srv.received_partials == []
    finally:
        srv.stop()


@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "ftp://tier3.example/api",
    "tier3.example/api",
])
def test_cloud_link_refuses_a_base_url_that_is_not_http(url):
    with pytest.raises(ValueError, match="http"):
        HTTPCloudLink(base_url=url)


def test_cloud_link_quotes_the_cluster_id_into_one_path_segment():
    seen = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: N802
            pass

        def do_GET(self) -> None:  # noqa: N802
            seen.append(self.path)
            self.send_response(204)
            self.end_headers()

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        link = HTTPCloudLink(base_url=f"http://127.0.0.1:{httpd.server_address[1]}/api")
        assert link.poll_refinement("cluster-A", timeout_s=2.0) is None
        assert link.poll_refinement("../x?y", timeout_s=2.0) is None
        assert seen == ["/api/refinement/cluster-A", "/api/refinement/..%2Fx%3Fy"]
    finally:
        httpd.shutdown()
        httpd.server_close()
