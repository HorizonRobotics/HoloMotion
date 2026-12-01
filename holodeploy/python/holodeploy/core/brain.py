"""Model-independent task identity and observation-anchored chunk provenance."""
from dataclasses import asdict, dataclass

from holodeploy.core.actions import integer_ns


@dataclass(frozen=True)
class TaskContext:
    version: int
    id: str
    revision: int
    instruction: str

    def validate(self):
        if type(self.version) is not int or self.version != 1:
            raise ValueError("unsupported task context version")
        integer_ns(self.revision, "task revision")
        if self.revision < 0 or not isinstance(self.id, str) or not self.id.strip() or len(self.id.encode()) > 256:
            raise ValueError("invalid task identity/revision")
        if not isinstance(self.instruction, str) or not self.instruction.strip() or len(self.instruction.encode()) > 65536:
            raise ValueError("invalid task instruction")

    def to_dict(self):
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError("task context must be a mapping")
        try:
            result = cls(**value)
        except TypeError as exc:
            raise ValueError("invalid task context fields") from exc
        result.validate()
        return result


@dataclass(frozen=True)
class ActionContext:
    version: int
    generation: int
    request_seq: int
    observation_stamp_ns: int
    task: TaskContext | None
    sample_index: int
    chunk_len: int

    def validate(self):
        for key in ("version", "generation", "request_seq", "observation_stamp_ns", "sample_index", "chunk_len"):
            integer_ns(getattr(self, key), key)
        if self.version != 1 or min(self.generation, self.request_seq) < 0:
            raise ValueError("invalid chunk context identity/version")
        if not 0 <= self.sample_index < self.chunk_len <= 1024:
            raise ValueError("invalid chunk sample index/length")
        if self.task is not None:
            self.task.validate()

    def to_dict(self):
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError("action context must be a mapping")
        value = dict(value)
        if value.get("task") is not None:
            value["task"] = TaskContext.from_dict(value["task"])
        try:
            result = cls(**value)
        except TypeError as exc:
            raise ValueError("invalid action context fields") from exc
        result.validate()
        return result
