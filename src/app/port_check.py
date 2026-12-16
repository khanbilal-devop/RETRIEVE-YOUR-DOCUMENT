"""Is the site's port free on this machine? Checked before the site starts, and on request:

    python3 -m src.app --check-port && docker compose up --build      # check first, then start Docker
    python3 -m src.app --check-port --port 8003

Why: Docker notices a taken port only at the very end of `docker compose up --build`, after the
build ("Bind for 0.0.0.0:8000 failed: port is already allocated"), where it is easy to miss. And
another program on the port can answer at http://localhost:8000 as if it were the site; on a Mac a
second server can even start on 127.0.0.1:8000 while Docker holds the port. So the site checks
first, and says what is wrong and what to do.
"""

import socket


def port_in_use(port):
    """True if something on this machine already listens on the port."""
    # 1. Something answers on this machine's own address (IPv4 or IPv6).
    for family, address in [(socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")]:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(1)
                if probe.connect_ex((address, port)) == 0:
                    return True
        except OSError:
            pass                                          # no IPv6 on this machine: nothing to ask
    # 2. Nothing answers, but a program may hold the port on another address: try to take it on all.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            # As servers do, so a port that was just let go counts as free.
            holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            holder.bind(("0.0.0.0", port))
    except OSError:
        return True
    return False


def busy_message(port):
    """What to tell the user when the port is taken: what it means, how to find the program, the two fixes."""
    # Another port to suggest: the next one up (or the one below, at the very top).
    other = port + 1
    if other > 65535:
        other = port - 1
    return "\n".join([
        f"Port {port} is already in use on this machine, so the site cannot start on it.",
        f"A page at http://localhost:{port} comes from that other program, not from a new start of this site.",
        "",
        "See what is using it:",
        f"  lsof -nP -iTCP:{port} -sTCP:LISTEN             (macOS, Linux)",
        f"  netstat -ano | findstr :{port}                 (Windows)",
        "  docker compose ps                            (is this site already running in Docker?)",
        "Then either stop that program (Ctrl+C in its window, kill <PID>, or docker compose down),",
        "or use another port:",
        f"  python3 -m src.app --port {other}                 (without Docker)",
        f"  APP_PORT={other} docker compose up --build        (Docker; or put APP_PORT={other} in .env)",
    ])


def check_port(port):
    """Stop with the message above if the port is taken."""
    if port_in_use(port):
        raise SystemExit(busy_message(port))
