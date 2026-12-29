import threading
import time


class LatestCamera:

    def __init__(self,cap):
        self.cap=cap
        self.condition=threading.Condition()
        self.stop_event=threading.Event()

        self.latest=None
        self.sequence=0
        self.last_delivered=0

        self.consumed=0
        self.skipped=0
        self.error=None

        self.thread=threading.Thread(
            target=self._capture_loop,
            name="CameraCapture",
            daemon=True
        )

        self.thread.start()

    def _capture_loop(self):
        try:
            while not self.stop_event.is_set():
                ok,frame=self.cap.read()

                timestamp=time.monotonic()

                if not ok:
                    raise RuntimeError("Camera read failed")

                with self.condition:
                    self.sequence+=1

                    self.latest=(
                        self.sequence,
                        timestamp,
                        frame
                    )

                    self.condition.notify_all()

        except Exception as exc:
            with self.condition:
                self.error=exc
                self.condition.notify_all()

        finally:
            self.cap.release()

    def read(self,timeout=2.0):

        with self.condition:
            ready=self.condition.wait_for(
                lambda:(
                    self.sequence>self.last_delivered
                    or self.error is not None
                    or self.stop_event.is_set()
                ),
                timeout=timeout
            )

            if self.error is not None:
                raise RuntimeError(
                    f"Camera thread failed: {self.error}"
                )

            if self.stop_event.is_set():
                raise RuntimeError("Camera stopped")

            if not ready or self.latest is None:
                raise RuntimeError("Camera frame timeout")

            seq,timestamp,frame=self.latest

            self.skipped+=max(
                0,seq-self.last_delivered-1
            )

            self.last_delivered=seq
            self.consumed+=1

            return frame,timestamp

    def stats(self):
        with self.condition:
            return {
                "captured":self.sequence,
                "consumed":self.consumed,
                "skipped":self.skipped
            }

    def close(self):
        self.stop_event.set()

        with self.condition:
            self.condition.notify_all()

        self.thread.join(timeout=2.0)

        if self.thread.is_alive():
            print("WARNING: Camera thread shutdown delayed")
