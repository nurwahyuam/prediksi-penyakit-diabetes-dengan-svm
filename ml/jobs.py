"""Job pelatihan di latar belakang untuk REST API (satu job pada satu waktu)."""
import threading
import time
import traceback

from .train import TrainingCancelled, run_training


class TrainingJob:
    def __init__(self, on_done=None):
        self._lock = threading.Lock()
        self._on_done = on_done
        self._cancel = False
        self._thread = None
        self._reset()

    def _reset(self):
        self.state = "idle"        # idle | running | done | error | cancelled
        self.log = []
        self.progress = 0.0
        self.stage = ""
        self.started = None
        self.finished = None
        self.error = None
        self.result = None
        self.config = None

    def _log(self, msg):
        with self._lock:
            self.log.append(f"{time.strftime('%H:%M:%S')}  {msg}")
            del self.log[:-500]

    def _progress(self, i, total, label):
        with self._lock:
            self.progress = round(100 * i / max(total, 1), 1)
            self.stage = label

    def running(self):
        return self.state == "running"

    def start(self, cfg):
        with self._lock:
            if self.state == "running":
                raise RuntimeError("Pelatihan sedang berjalan.")
            self._cancel = False
        self._reset()
        self.state, self.started, self.config = "running", time.time(), cfg.to_dict()
        self._thread = threading.Thread(target=self._run, args=(cfg,), daemon=True)
        self._thread.start()

    def cancel(self):
        if self.state == "running":
            self._cancel = True
            self._log("Pembatalan diminta; berhenti setelah tahap saat ini selesai.")

    def _run(self, cfg):
        try:
            out = run_training(cfg, log=self._log, progress=self._progress, should_stop=lambda: self._cancel)
            slim = dict(out)
            slim["results"] = [{k: v for k, v in r.items() if k != "Confusion_matrix"} for r in out["results"]]
            self.result, self.progress, self.state = slim, 100.0, "done"
            if self._on_done:
                self._on_done(out)
        except TrainingCancelled:
            self.state = "cancelled"
            self._log("Pelatihan dibatalkan.")
        except Exception as exc:
            self.state, self.error = "error", str(exc)
            self._log("GALAT: " + str(exc))
            self._log(traceback.format_exc().strip().splitlines()[-1])
        finally:
            self.finished = time.time()

    def status(self):
        with self._lock:
            return {"state": self.state, "progress": self.progress, "stage": self.stage, "error": self.error,
                    "started": self.started, "finished": self.finished, "log": list(self.log[-200:]),
                    "result": self.result, "config": self.config}
