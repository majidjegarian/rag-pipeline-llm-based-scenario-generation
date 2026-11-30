import logging
import sys

from webui.components.logs_viewer import StreamlitLogHandler


class DualLogger:
    """Logs to stdout and to the in-app log panel."""

    def __init__(self, name="asam_rag", level=logging.INFO):
        self.console = logging.getLogger(name)
        self.console.setLevel(level)
        self.console.propagate = False
        if not self.console.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
            self.console.addHandler(handler)

    def info(self, message):
        self.console.info(message)
        StreamlitLogHandler.add_log("INFO", message)

    def warning(self, message):
        self.console.warning(message)
        StreamlitLogHandler.add_log("WARNING", message)

    def error(self, message):
        self.console.error(message)
        StreamlitLogHandler.add_log("ERROR", message)


logger = DualLogger()
