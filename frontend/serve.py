"""Minimal local server to serve the frontend UI alongside project files."""

import http.server
import os
import sys

PORT = 5500


def main():
    # Serve from the project root so the frontend can access ../predictions/
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(project_root)
    handler = http.server.SimpleHTTPRequestHandler
    with http.server.HTTPServer(("127.0.0.1", PORT), handler) as httpd:
        print(f"Serving MP137 Predictions Dashboard at http://127.0.0.1:{PORT}/frontend/index.html")
        print("Press Ctrl+C to stop.\n")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
