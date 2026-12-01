"""Framework-neutral model bundle identities, shared with hd-core."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class ModelAsset:
    id: str
    role: str
    path: str
    sha256: str


@dataclass(frozen=True)
class AssetManifest:
    version: int
    location: str
    backend: str
    requirements: dict[str, str]
    files: list[ModelAsset]

    def validate(self):
        if type(self.version) is not int or self.version != 1 or self.location not in ("local", "external"):
            raise ValueError("invalid asset manifest version/location")
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError("invalid asset backend")
        if not isinstance(self.requirements, dict) or any(
                not isinstance(k, str) or not k or not isinstance(v, str) or not v
                for k, v in self.requirements.items()):
            raise ValueError("invalid backend requirements")
        if not isinstance(self.files, list) or not self.files:
            raise ValueError("asset manifest must contain files")
        ids = set()
        for f in self.files:
            if any(not isinstance(v, str) or not v for v in (f.id, f.role, f.path, f.sha256)):
                raise ValueError("invalid model asset")
            if f.id in ids or len(f.sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in f.sha256):
                raise ValueError("duplicate asset id or invalid pinned SHA-256")
            ids.add(f.id)

    def accepts(self, actual):
        self.validate()
        actual.validate()
        def identity(m):
            return sorted((f.id, f.role, f.sha256.lower()) for f in m.files)
        if self.backend != actual.backend or self.requirements != actual.requirements or identity(self) != identity(actual):
            raise ValueError("model bundle backend/asset identity mismatch")

    def verify_local(self, base=Path(".")):
        self.validate()
        if self.location == "external":
            return
        for f in self.files:
            digest = sha256()
            with (Path(base) / f.path).open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != f.sha256.lower():
                raise ValueError(f"asset {f.id} SHA-256 mismatch")

    def check_backend(self, backend, available):
        self.validate()
        if self.backend != backend or any(available.get(k) != v for k, v in self.requirements.items()):
            raise ValueError("model backend environment does not satisfy manifest")

    def to_dict(self):
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        try:
            value = dict(value)
            value["files"] = [ModelAsset(**f) for f in value["files"]]
            result = cls(**value)
            result.validate()
            return result
        except (TypeError, KeyError) as exc:
            raise ValueError("invalid asset manifest fields") from exc
