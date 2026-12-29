"""Redact protected secrets from a tar archive before it is kept or handed on."""

from __future__ import annotations

import codecs
import gzip
import tarfile
import tempfile
import unicodedata
import zlib
from dataclasses import dataclass
from tarfile import BLOCKSIZE, HeaderError, ReadError
from typing import IO, Any, BinaryIO, Self

from cayu.vaults.redaction import SecretRedactor, _base64_forms

# The read size only paces the copy; each scan keeps what a secret spanning two reads needs.
_READ_BYTES = 1024 * 1024
_GZIP_MAGIC = b"\x1f\x8b"
_OTHER_ENCODINGS = ("utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be", "latin-1")


class SecretInBinaryFileError(ValueError):
    """A file that isn't text holds a protected secret, so it can't be redacted safely."""

    def __init__(self, path: str) -> None:
        super().__init__(f"A binary file in the archive holds a protected secret: {path}")
        self.path = path


@dataclass(frozen=True)
class TarRedactionResult:
    """The regular files whose text had a protected secret replaced."""

    redacted_paths: tuple[str, ...]


class _StrictTarInfo(tarfile.TarInfo):
    """Accept one end of an archive, its marker with only padding after it.

    ``tarfile`` ends quietly at any single empty block and at some damaged headers,
    which would drop the members after them.
    """

    @classmethod
    def fromtarfile(cls, tarfile: tarfile.TarFile) -> Self:
        try:
            return super().fromtarfile(tarfile)
        except HeaderError as error:
            stream = tarfile.fileobj
            # An empty block; this error has no public name. Any other bad header would
            # end the archive quietly, so it becomes an error that doesn't.
            if type(error).__name__ != "EOFHeaderError" or stream is None:
                raise ReadError("damaged header") from None
            if len(marker := stream.read(BLOCKSIZE)) != BLOCKSIZE or any(marker):
                raise ReadError("incomplete end marker") from None
            # Reading to the end also has a gzip stream check its checksum and size.
            while padding := stream.read(_READ_BYTES):
                if any(padding):
                    raise ReadError("data after the end marker") from None
            raise


class _Replayed:
    """A source whose first bytes were read to recognize it."""

    def __init__(self, first: bytes, source: BinaryIO) -> None:
        self._first = first
        self._source = source

    def read(self, size: int = -1) -> bytes:
        if not self._first:
            return self._source.read(size)
        if size < 0:
            size = len(self._first)
        data, self._first = self._first[:size], self._first[size:]
        return data


def _plain_tar(source: BinaryIO) -> Any:
    """``source`` as plain tar bytes; a gzip stream is checked, which ``tarfile`` doesn't do."""

    first = b""
    while len(first) < len(_GZIP_MAGIC) and (more := source.read(len(_GZIP_MAGIC) - len(first))):
        first += more
    replayed: Any = _Replayed(first, source)
    return gzip.GzipFile(fileobj=replayed, mode="rb") if first == _GZIP_MAGIC else replayed


def redact_tar_stream(
    source: BinaryIO, destination: BinaryIO, redactor: SecretRedactor
) -> TarRedactionResult:
    """Copy a tar archive from ``source`` to ``destination`` with ``redactor``'s secrets removed.

    Each secret in a text file (valid UTF-8 with no NUL byte) is replaced with
    ``REDACTED_SECRET``, also with other line endings, with its accents composed or
    decomposed, and in the escaped forms JSON and Python text give any of these. A binary
    file holding one, as UTF-8, UTF-16, UTF-32 or Latin-1, is refused with
    ``SecretInBinaryFileError``, since cutting bytes out of it would corrupt it
    silently. The archive is also refused, with ``ValueError``, when a name, link
    target or owner name holds one, when a member is not a file, directory or link,
    and when it is damaged or cut short. When ``redactor`` was built with
    ``with_base64_forms()``, each spelling's standard and URL-safe base64 forms
    are matched too (in text files, binary files, names and link targets; inside
    a longer encoded value, up to one character at each edge may stay). Base64
    broken across lines, hex, compressed or encrypted content, and a secret
    encoded twice can't be recognized.

    ``source`` is a plain or gzip-compressed tar; ``destination`` is written as plain PAX tar. Headers
    are written anew from the fields above plus mode, owner ids and time: other PAX
    records, such as extended attributes, are left out, and a sparse file becomes an
    ordinary one. Files are spooled to temporary files, one at a time. The call blocks,
    so run it in a thread from async code, and write ``destination`` somewhere you can
    discard: a refusal leaves it partial.
    """

    if not isinstance(redactor, SecretRedactor):
        raise TypeError("redact_tar_stream requires a SecretRedactor.")
    scanner = _SecretScanner(redactor)
    try:
        return _redact_members(_plain_tar(source), destination, scanner)
    except (tarfile.TarError, gzip.BadGzipFile, zlib.error, EOFError, OverflowError):
        raise ValueError("The archive is damaged or ends early.") from None


def _redact_members(
    source: Any, destination: BinaryIO, scanner: _SecretScanner
) -> TarRedactionResult:
    redacted: list[str] = []
    with (
        # Named encodings: the default is the machine's.
        tarfile.open(
            fileobj=source,
            mode="r|",
            tarinfo=_StrictTarInfo,
            encoding="utf-8",
            errors="surrogateescape",
        ) as reader,
        tarfile.open(
            fileobj=destination,
            mode="w|",
            format=tarfile.PAX_FORMAT,
            encoding="utf-8",
            errors="surrogateescape",
        ) as writer,
    ):
        for member in reader:
            info = _clean_header(member, scanner)
            if not member.isreg():
                writer.addfile(info)
                continue
            content = reader.extractfile(member)
            if content is None:
                raise ValueError("An archive member could not be read.")
            with tempfile.TemporaryFile() as original, tempfile.TemporaryFile() as clean:
                found, text = scanner.copy(content, original)
                if original.tell() != member.size:
                    raise ReadError("unexpected end of data")
                kept: IO[bytes] = original
                if found:
                    if not text:
                        raise SecretInBinaryFileError(member.name)
                    scanner.redact(original, clean)
                    kept = clean
                    redacted.append(member.name)
                info.size = kept.tell()
                kept.seek(0)
                writer.addfile(info, kept)
    return TarRedactionResult(tuple(redacted))


def _clean_header(member: tarfile.TarInfo, scanner: _SecretScanner) -> tarfile.TarInfo:
    """A new header holding only checked fields, so nothing unchecked is carried over."""

    info = tarfile.TarInfo(member.name)
    if member.isreg():
        info.type = tarfile.REGTYPE
    elif member.isdir() or member.issym() or member.islnk():
        info.type = member.type
        info.linkname = "" if member.isdir() else member.linkname
    else:
        raise ValueError("An archive member is not a file, directory or link.")
    info.mode, info.mtime = member.mode, member.mtime
    info.uid, info.gid = member.uid, member.gid
    info.uname, info.gname = member.uname, member.gname
    for value in (info.name, info.linkname, info.uname, info.gname):
        if scanner.holds_secret(value.encode("utf-8", "surrogateescape")):
            raise ValueError("An archive member's name, link or owner holds a protected secret.")
    return info


class _SecretScanner:
    """Find a redactor's secrets in bytes at copy speed, and redact the files that hold one."""

    def __init__(self, redactor: SecretRedactor) -> None:
        self._redactor, self._other_encodings = _every_form(redactor)
        longest = max((self._redactor.max_secret_utf8_bytes, *map(len, self._other_encodings)))
        self._overlap = max(longest - 1, 0)

    def holds_secret(self, data: bytes) -> bool:
        return self._redactor.contains_secret_bytes(data) or any(
            pattern in data for pattern in self._other_encodings
        )

    def copy(self, content: IO[bytes], spool: IO[bytes]) -> tuple[bool, bool]:
        """Copy ``content``; return (whether it holds a secret, whether it is text)."""

        decoder = codecs.getincrementaldecoder("utf-8")()
        found, text = False, True
        tail = b""
        while chunk := content.read(_READ_BYTES):
            spool.write(chunk)
            window = tail + chunk
            found = found or self.holds_secret(window)
            tail = window[-self._overlap :] if self._overlap else b""
            text = text and b"\x00" not in chunk and _decodes(decoder, chunk)
        return found, text and _decodes(decoder, b"", final=True)

    def redact(self, original: IO[bytes], clean: IO[bytes]) -> None:
        original.seek(0)
        stream = self._redactor.stream_bytes()
        while chunk := original.read(_READ_BYTES):
            clean.write(stream.feed(chunk))
        clean.write(stream.finish_complete())
        # The copy leaves here only if the scan that found the secret no longer does.
        clean.seek(0)
        with tempfile.TemporaryFile() as discarded:
            still_found, _ = self.copy(clean, discarded)
        if still_found:
            raise ValueError("A protected secret could not be removed from a text file.")


def _every_form(redactor: SecretRedactor) -> tuple[SecretRedactor, tuple[bytes, ...]]:
    """Every form in which the scrub knows a secret, built outward as a program would.

    Spellings come first (line endings, composed or decomposed accents), then the escapes
    and (when enabled) base64 forms of each spelling, then the bytes of each of those.
    The redactor holds the text forms, which it finds and replaces as UTF-8; the byte
    strings are the same forms in other encodings, which are only found.
    """

    source_spelled = {text for value in redactor._source_values for text in _spellings(value)}
    spelled = source_spelled | {
        text for value in redactor._literal_values for text in _spellings(value)
    }
    if redactor._include_base64_forms:
        spelled |= {form for text in source_spelled for form in _base64_forms(text)}
    # Twice, since a CLI's record nests JSON text inside JSON.
    forms = SecretRedactor(tuple(spelled)).with_python_repr_forms().with_python_repr_forms()
    encoded = {
        data
        for value in forms._values
        for encoding in _OTHER_ENCODINGS
        if (data := _encoded(value, encoding)) is not None
    }
    return forms, tuple(encoded - {_encoded(value, "utf-8") for value in forms._values})


def _spellings(value: str) -> set[str]:
    lines = value.replace("\r\n", "\n")
    return {
        unicodedata.normalize(form, text)
        for text in (value, lines, lines.replace("\n", "\r\n"))
        for form in ("NFC", "NFD")
    } | {value}


def _encoded(text: str, encoding: str) -> bytes | None:
    try:
        return text.encode(encoding, "surrogatepass")
    except UnicodeEncodeError:
        return None


def _decodes(decoder: codecs.IncrementalDecoder, data: bytes, *, final: bool = False) -> bool:
    try:
        decoder.decode(data, final)
    except UnicodeDecodeError:
        return False
    return True
