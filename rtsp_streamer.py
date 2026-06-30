import threading, time, collections

class NonBlockingStreamer:
    def __init__(self, writer, maxlen=3):
        self.out = writer
        self.buf = collections.deque(maxlen=maxlen)  # drop oldest
        self.cv = threading.Condition()
        self.running = True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def push(self, frame):
        with self.cv:
            if len(self.buf) == self.buf.maxlen:
                self.buf.popleft()  # drop oldest
            self.buf.append(frame)
            self.cv.notify()

    def _run(self):
        while self.running:
            with self.cv:
                while not self.buf and self.running:
                    self.cv.wait(timeout=0.02)
                if not self.running:
                    break
                frame = self.buf.popleft()
            try:
                self.out.write(frame)
            except Exception:
                pass

    def stop(self):
        self.running = False
        with self.cv:
            self.cv.notify_all()
        self.t.join(timeout=0.5)
        try:
            self.out.release()
        except Exception:
            pass
        time.sleep(0.2)  # let downstream flush
