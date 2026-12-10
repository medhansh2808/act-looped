"""Open byte ranges of an uncompressed ABC tar as seekable files."""

from dataclasses import dataclass
import io
import json
from pathlib import Path


class MemberReader(io.RawIOBase):
    def __init__(self, path, offset, size):
        super().__init__()
        self.archive = None
        try:
            self.archive = path.open("rb")
        except FileNotFoundError:
            if path.suffix != ".part":
                raise
            self.archive = path.with_suffix("").open("rb")
        self.offset = offset
        self.size = size
        self.position = 0
        self.archive.seek(offset)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        position = base[whence] + offset
        if position < 0:
            raise OSError("Negative seek in ABC archive member")
        self.archive.seek(self.offset + position)
        self.position = position
        return position

    def readinto(self, buffer):
        remaining = max(0, self.size - self.position)
        count = self.archive.readinto(memoryview(buffer)[:remaining])
        self.position += count
        return count

    def close(self):
        if self.archive is not None:
            self.archive.close()
        super().close()


@dataclass(frozen=True)
class ArchiveMember:
    archive: Path
    offset: int
    size: int

    def open(self):
        return io.BufferedReader(MemberReader(self.archive, self.offset, self.size))

    def read_bytes(self):
        with self.open() as stream:
            data = stream.read()
        if len(data) != self.size:
            raise OSError(f"ABC archive member at offset {self.offset} is incomplete")
        return data


def read_archive_index(index_path, domain):
    index = json.loads(index_path.read_text())
    if index.get("data_domain", "real") != domain:
        raise ValueError(f"Data domain {domain!r} does not match the archive index at {index_path}")
    path = index_path.parent / index["archive"]
    if not path.exists() and path.suffix == ".part":
        path = path.with_suffix("")
    if path.stat().st_size < index["snapshot_bytes"]:
        raise ValueError(f"{path} is shorter than the archive snapshot recorded in {index_path}")
    return index, path


def indexed_episodes(index_path, split, domain):
    index, path = read_archive_index(index_path, domain)
    for episode, members in sorted(index["members"][split].items()):
        yield episode, *(ArchiveMember(path, *members[name]) for name in (
            "episode_metadata.json", "states_actions.bin", "combined_camera-images-rgb.mp4",
        ))
