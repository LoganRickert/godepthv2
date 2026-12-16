"""Local Chrome tab input. Keep only the newest JPEG and 120 ms of PCM."""

import queue
import threading

import cv2
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve
import numpy as np

from .protocol import AUDIO_CHANNELS, AUDIO_CHUNK_MS, AUDIO_RATE

ORIGIN = "chrome-extension://jldcpajkifdpojgbeokbjhoemhpkhcmm"
PCM_BYTES = AUDIO_RATE * AUDIO_CHANNELS * 2 * AUDIO_CHUNK_MS // 1000


class BrowserCast:
    """Keep the local endpoint available across independent browser sessions."""

    def __init__(self, port=18765):
        self.lock = threading.Lock()
        self.closed = False
        self.session = None
        self.server = serve(self.receive, "127.0.0.1", port, origins=[ORIGIN],
                            compression=None, max_size=2**21, close_timeout=1)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def receive(self, client):
        with self.lock:
            if self.closed or (self.session and not self.session.done.is_set()):
                return
            self.session = session = CastSession(client)
        session.receive()

    def claim(self):
        """Start the Go only once the extension has delivered actual video."""
        with self.lock:
            session = self.session
            if not session or session.done.is_set() or session.claimed or session.frames.empty():
                return None
            session.claimed = True
            return session

    def close(self):
        with self.lock:
            self.closed = True
            session = self.session
        self.server.shutdown()
        if session:
            session.close()
        self.thread.join(timeout=2)


class CastSession:
    def __init__(self, client):
        self.client = client
        self.done = threading.Event()
        self.claimed = False
        self.frames = queue.Queue(1)
        self.audio = queue.Queue(3)

    def receive(self):
        try:
            for packet in self.client:
                if self.done.is_set():
                    break
                if not isinstance(packet, bytes):
                    break
                if packet.startswith(b'V'):
                    target = self.frames
                elif packet.startswith(b'A') and len(packet) == PCM_BYTES + 1:
                    target = self.audio
                else:
                    break
                if target.full():
                    try:
                        target.get_nowait()
                    except queue.Empty:
                        pass
                target.put_nowait(packet[1:])
        except ConnectionClosed:
            pass
        finally:
            self.done.set()

    def control(self, command):
        if not self.done.is_set():
            try:
                self.client.send(command)
            except ConnectionClosed:
                self.done.set()

    def take(self, target):
        while not self.done.is_set():
            try:
                return target.get(timeout=0.1)
            except queue.Empty:
                pass
        return None

    def read(self):
        data = self.take(self.frames)
        if data is None:
            return None
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def release(self, frame):
        pass

    def close(self):
        self.done.set()
        self.client.close()
