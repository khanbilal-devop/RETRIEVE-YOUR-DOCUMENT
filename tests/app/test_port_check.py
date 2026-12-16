"""The check that the site's port is free (src/app/port_check.py), with real sockets on spare ports."""

import socket

import pytest

from src.app import port_check


def free_port():
    """A port nothing listens on: the system picks one, and it is let go again."""
    with socket.socket() as spare:
        spare.bind(("127.0.0.1", 0))
        return spare.getsockname()[1]


def test_a_port_with_a_listener_on_this_machine_is_in_use():
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        assert port_check.port_in_use(busy.getsockname()[1])


def test_a_port_held_on_all_addresses_is_in_use():
    with socket.socket() as busy:
        busy.bind(("0.0.0.0", 0))
        busy.listen()
        assert port_check.port_in_use(busy.getsockname()[1])


def test_a_free_port_is_not_in_use():
    assert not port_check.port_in_use(free_port())


def test_message_says_what_is_wrong_and_how_to_fix_it():
    message = port_check.busy_message(8000)
    assert message.startswith("Port 8000 is already in use")
    assert "not from a new start of this site" in message           # a 200 there is not this site
    assert "lsof -nP -iTCP:8000 -sTCP:LISTEN" in message
    assert "docker compose ps" in message
    assert "stop that program" in message
    assert "python3 -m src.app --port 8001" in message
    assert "APP_PORT=8001 docker compose up --build" in message


def test_message_at_the_top_port_suggests_the_one_below():
    assert "--port 65534" in port_check.busy_message(65535)


def test_check_port_stops_on_a_taken_port():
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        with pytest.raises(SystemExit, match=f"Port {port} is already in use"):
            port_check.check_port(port)


def test_check_port_lets_a_free_port_through():
    port_check.check_port(free_port())


def test_a_port_held_but_not_listening_is_in_use():
    # Nothing answers on it, but a program holds it, so the site could not take it either.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("0.0.0.0", 0))
        port = holder.getsockname()[1]
        assert port_check.port_in_use(port)


def test_a_machine_without_ipv6_is_checked_on_ipv4(monkeypatch):
    real_socket = socket.socket

    def no_ipv6(family=socket.AF_INET, *args, **kwargs):
        # As on a machine with IPv6 switched off: an IPv6 socket cannot be made.
        if family == socket.AF_INET6:
            raise OSError("Address family not supported by protocol")
        return real_socket(family, *args, **kwargs)

    monkeypatch.setattr(port_check.socket, "socket", no_ipv6)
    assert not port_check.port_in_use(free_port())
    with real_socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        assert port_check.port_in_use(busy.getsockname()[1])
