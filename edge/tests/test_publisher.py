"""Link-drop test for CloudPublisher against a fake hub: nothing is lost and ambulance records go first.

Run: python3 -m tests.test_publisher   (needs only `requests`)
"""

import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from reflex.publisher import CloudPublisher

received = []
hub_down = threading.Event()


class Hub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.headers["Authorization"] == "Bearer test-token"
        if hub_down.is_set():
            self.send_response(503)
        else:
            received.extend(body if isinstance(body, list) else [body])
            self.send_response(200)
        self.end_headers()

    def log_message(self, *_):
        pass


def rec(event, i):
    return {"timestamp": f"t{i}", "source": "cam1", "event": event}


def main():
    srv = HTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as spool:
        pub = CloudPublisher(f"http://127.0.0.1:{srv.server_port}", "test-token", spool)

        # 1. Normal: an ambulance record arrives fast.
        t0 = time.time()
        pub.publish(rec("ambulance_detected", 0))
        while not received:
            time.sleep(0.005)
        print(f"live delivery: {1000 * (time.time() - t0):.0f} ms")

        # 2. Hub down (503), then the network itself is unreachable (wrong port): records pile up in the spool.
        hub_down.set()
        for i in range(1, 6):
            pub.publish(rec("snapshot", i))
        pub.publish(rec("ambulance_detected", 6))
        time.sleep(1.5)
        assert len(received) == 1, received
        print(f"during outage: queued={pub.pending()}")

        # 3. Link back: everything delivered, ambulance first.
        hub_down.clear()
        deadline = time.time() + 10
        while len(received) < 7 and time.time() < deadline:
            time.sleep(0.05)
        order = [r["timestamp"] for r in received]
        print("delivery order after recovery:", order[1:])
        assert len(received) == 7 and order[1] == "t6", order
        assert pub.pending() == 0
        pub.close()

        # 4. Process crash with the hub unreachable: a new publisher picks up the spool.
        dead = CloudPublisher("http://127.0.0.1:9", "test-token", spool)
        dead.publish(rec("ambulance_detected", 7))
        dead._stop.set()
        n = len(received)
        CloudPublisher(f"http://127.0.0.1:{srv.server_port}", "test-token", spool)
        deadline = time.time() + 5
        while len(received) == n and time.time() < deadline:
            time.sleep(0.05)
        assert received[-1]["timestamp"] == "t7"
        print("restart recovery: ok")
    print("PASS")


if __name__ == "__main__":
    main()
