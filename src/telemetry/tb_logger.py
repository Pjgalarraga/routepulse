from pathlib import Path
import time
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


class TensorBoardScalarLogger:
    def __init__(self, log_dir: str = "runs/smoke_1") -> None:
        self.path = Path(log_dir)
        self.path.mkdir(parents=True, exist_ok=True)
        self._writer = EventFileWriter(str(self.path))

    def log_scalar(self, tag: str, value: float, step: int = 0) -> None:
        summary = Summary(value=[Summary.Value(tag=tag, simple_value=float(value))])
        event = Event(wall_time=time.time(), step=int(step), summary=summary)
        self._writer.add_event(event)

    def close(self) -> None:
        self._writer.flush()
        self._writer.close()