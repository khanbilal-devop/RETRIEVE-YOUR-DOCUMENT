"""Serve the results site on a local address with Python's own web server."""

import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.app.layout import NAV
from src.app.pages import render
from src.app.port_check import busy_message
from src.app.published import published_results


def make_handler():
    """A request handler that builds each page fresh on every visit (so a new judge run shows up)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0].split("#")[0]
            body = render(path, published_results())
            if body is None:
                self.send_error(404, "No such page")
                return
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            return                                         # keep the terminal quiet

    return Handler


def serve(host, port):
    """Start the server and keep it running until Ctrl+C."""
    try:
        server = ThreadingHTTPServer((host, port), make_handler())
    except OSError as error:
        # A taken port (main() checks first, but a program can take it in between).
        if error.errno == errno.EADDRINUSE:
            raise SystemExit(busy_message(port))
        raise SystemExit(f"Could not start the server on {host}:{port} ({error}). Try another --port.")
    shown = "localhost" if host in ["0.0.0.0", "127.0.0.1"] else host
    print(f"Results: http://{shown}:{port}   (Ctrl+C to stop)")
    print("Pages: " + ", ".join(path for path, _ in NAV) + "   (fresh judge runs are on /judge)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
