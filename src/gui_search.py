"""Cancellable search scheduling for Tk widgets."""


class DebouncedCall:
    def __init__(self, owner, callback, delay=250):
        self.owner, self.callback, self.delay = owner, callback, delay
        self.timer = None

    @property
    def pending(self):
        return self.timer is not None

    def trigger(self, *args):
        self.cancel()
        self.timer = self.owner.after(self.delay, self._run)

    def _run(self):
        self.timer = None
        self.callback()

    def cancel(self):
        if self.timer is not None:
            self.owner.after_cancel(self.timer)
            self.timer = None

    def flush(self):
        self.cancel()
        self.callback()
