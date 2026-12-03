import multiprocessing as mp


class ProcessController:

    def __init__(self, target, args=()):

        self.context = mp.get_context("spawn")

        self.target = target
        self.args = args

        self.process = None
        self.stop_event = None

    def start(self):

        if self.process is not None:
            if self.process.is_alive():
                raise RuntimeError("Pipeline already running")

        self.stop_event = self.context.Event()

        self.process = self.context.Process(
            target=self.target,
            args=(self.stop_event, *self.args),
            daemon=True
        )

        self.process.start()

        print(
            f"[PROCESS] Started PID={self.process.pid}",
            flush=True
        )

    def stop(self):

        if self.process is None:
            return

        print("[PROCESS] Requesting shutdown", flush=True)

        self.stop_event.set()

        self.process.join(timeout=3)

        if self.process.is_alive():

            print(
                "[PROCESS] Graceful shutdown timeout",
                flush=True
            )

            self.process.terminate()
            self.process.join(timeout=2)

        if self.process.is_alive():

            print(
                "[PROCESS] Force killing pipeline",
                flush=True
            )

            self.process.kill()
            self.process.join(timeout=2)

        if self.process.is_alive():
            raise RuntimeError("Cannot terminate pipeline")

        self.process.close()

        self.process = None
        self.stop_event = None

        print("[PROCESS] Pipeline stopped", flush=True)

    def restart(self):

        self.stop()
        self.start()

