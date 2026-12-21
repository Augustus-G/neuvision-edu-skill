"""Work-based progress events shared by restoration workers and the Qt overlay."""


class ProcessingProgress:
    def __init__(self, callback=None, start=0.0, end=1.0):
        self.callback = callback
        self.start = start
        self.end = end

    def span(self, start, end):
        scale = self.end - self.start
        return ProcessingProgress(self.callback, self.start + scale * start, self.start + scale * end)

    def update(self, fraction, stage, *, completed=None, total=None, unit=""):
        if self.callback is None:
            return
        fraction = min(1.0, max(0.0, float(fraction)))
        self.callback({
            "fraction": self.start + (self.end - self.start) * fraction,
            "stage": stage,
            "completed": completed,
            "total": total,
            "unit": unit,
        })
