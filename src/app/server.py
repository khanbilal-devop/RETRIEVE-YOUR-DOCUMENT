"""Serve the results page on a local address with Python's own web server."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.app.page import build_page
from src.app.published import published_results


def make_handler():
    """A request handler that builds the page fresh on every visit (so a new judge run shows up)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ["/", "/index.html"]:
                self.send_error(404, "Only / is served")
                return
            body = build_page(published_results()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return                                         # keep the terminal quiet

    return Handler


def serve(host, port):
    """Start the server and keep it running until Ctrl+C."""
    try:
        server = ThreadingHTTPServer((host, port), make_handler())
    except OSError as error:
        raise SystemExit(f"Could not start the server on {host}:{port} ({error}). Is the port in use? Try --port.")
    shown = "localhost" if host in ["0.0.0.0", "127.0.0.1"] else host
    print(f"Results page: http://{shown}:{port}   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
