"""Structured (JSON) logging setup.

`print("error happened")` is useless at 3am. Every log line here carries a
timestamp, level, logger name, and module -- and any structured context passed
via `extra={...}` (the offending payload, the Kafka offset, the reason a record
was quarantined) is merged into the JSON object, so an alert or log search has
the information needed to trace a failure back to the exact event that caused it.
"""
import json
import logging
import sys

# Standard LogRecord attributes we don't want to duplicate into the JSON body;
# anything else on the record (passed via `extra=`) is treated as structured context.
_RESERVED = set(vars(logging.makeLogRecord({})).keys()) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger
