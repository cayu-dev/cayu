"""redact_tar_stream: scrub secrets from a workspace archive, refusing what it can't clean."""

from __future__ import annotations

import base64
import gzip
import io
import json
import tarfile
import unicodedata

import pytest

from cayu.vaults import (
    REDACTED_SECRET,
    SecretInBinaryFileError,
    SecretRedactor,
    redact_tar_stream,
)

SECRET = "fake-login-value"
_MIB = 1024 * 1024


def _file(name: str, content: bytes = b"", **fields) -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.size = len(content)
    for field, value in fields.items():
        setattr(info, field, value)
    return info, content


def _archive(*members: tuple[tarfile.TarInfo, bytes], mode: str = "w") -> io.BytesIO:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode=mode, format=tarfile.PAX_FORMAT) as archive:
        for info, content in members:
            archive.addfile(info, io.BytesIO(content))
    buffer.seek(0)
    return buffer


def _redact(source: io.BytesIO, *secrets: str, redactor: SecretRedactor | None = None):
    """Return (redacted paths, {name: (header, content)}, the output's bytes)."""

    destination = io.BytesIO()
    active = redactor if redactor is not None else SecretRedactor(secrets or [SECRET])
    result = redact_tar_stream(source, destination, active)
    destination.seek(0)
    with tarfile.open(fileobj=destination, mode="r:") as archive:
        found = {}
        for member in archive:
            content = archive.extractfile(member) if member.isreg() else None
            found[member.name] = (member, None if content is None else content.read())
    return result.redacted_paths, found, destination.getvalue()


@pytest.mark.parametrize("mode", ["w", "w:gz"])
def test_text_is_redacted_and_everything_else_is_kept(mode):
    source = _archive(
        _file("repo", type=tarfile.DIRTYPE),
        _file("repo/log.txt", f"token {SECRET} and {SECRET}\n".encode(), mode=0o755, mtime=7),
        _file("repo/clean.bin", b"\x00\xff\x01 no secret"),
        _file("repo/split.txt", ("é" * 10 + SECRET).encode()),
        _file("repo/link", type=tarfile.SYMTYPE, linkname="log.txt"),
        _file("repo/hard", type=tarfile.LNKTYPE, linkname="repo/log.txt"),
        mode=mode,
    )
    redacted, found, output = _redact(source)
    assert redacted == ("repo/log.txt", "repo/split.txt")
    header, content = found["repo/log.txt"]
    assert content == f"token {REDACTED_SECRET} and {REDACTED_SECRET}\n".encode()
    assert (header.mode, header.mtime) == (0o755, 7)
    assert found["repo/clean.bin"][1] == b"\x00\xff\x01 no secret"
    assert found["repo/split.txt"][1] == ("é" * 10 + REDACTED_SECRET).encode()
    assert found["repo"][0].isdir()
    assert found["repo/link"][0].issym() and found["repo/link"][0].linkname == "log.txt"
    assert found["repo/hard"][0].islnk() and found["repo/hard"][0].linkname == "repo/log.txt"
    assert SECRET.encode() not in output


@pytest.mark.parametrize("before", range(_MIB - len(SECRET) - 1, _MIB + 2))
def test_a_secret_is_found_at_every_offset_across_a_read(before):
    _, found, _ = _redact(_archive(_file("large.txt", b"x" * before + SECRET.encode() + b"\n")))
    assert found["large.txt"][1] == b"x" * before + REDACTED_SECRET.encode() + b"\n"


@pytest.mark.parametrize(
    "content",
    [
        b"\x00binary " + SECRET.encode(),
        b"\xff\xfe" + SECRET.encode(),
        b"x" * (_MIB - 5) + SECRET.encode() + b"\x00",
        # Cut inside a multibyte character: not text, though every full character decodes.
        SECRET.encode() + "é".encode()[:1],
        SECRET.encode("utf-16"),
        SECRET.encode("utf-16-be"),
        SECRET.encode("utf-32-le"),
    ],
)
def test_a_binary_file_holding_a_secret_is_refused(content):
    with pytest.raises(SecretInBinaryFileError) as raised:
        _redact(_archive(_file("repo/build.bin", content)))
    assert raised.value.path == "repo/build.bin"
    assert SECRET not in str(raised.value)


@pytest.mark.parametrize(
    "member",
    [
        _file(f"repo/{SECRET}.txt", b"x"),
        _file(f"{'long/' * 60}{SECRET}", b"x"),
        _file("link", type=tarfile.SYMTYPE, linkname=f"/home/{SECRET}"),
        _file("hard", type=tarfile.LNKTYPE, linkname=SECRET),
        _file("owner", b"x", uname=SECRET),
        _file("group", b"x", gname=SECRET),
    ],
)
def test_a_secret_in_a_header_field_is_refused(member):
    with pytest.raises(ValueError, match="holds a protected secret") as raised:
        _redact(_archive(member))
    assert SECRET not in str(raised.value)


@pytest.mark.parametrize(
    "headers", [{f"SCHILY.xattr.user.{SECRET}": "1"}, {"SCHILY.xattr.user.note": SECRET}]
)
def test_other_pax_records_are_never_carried_over(headers):
    source = io.BytesIO()
    with tarfile.open(
        fileobj=source, mode="w", format=tarfile.PAX_FORMAT, pax_headers={"comment": SECRET}
    ) as archive:
        info, content = _file("a.txt", b"clean", pax_headers=headers)
        archive.addfile(info, io.BytesIO(content))
    assert SECRET.encode() in source.getvalue()
    source.seek(0)
    redacted, found, output = _redact(source)
    assert redacted == () and found["a.txt"][1] == b"clean"
    assert SECRET.encode() not in output


@pytest.mark.parametrize("kind", [tarfile.FIFOTYPE, tarfile.CHRTYPE, tarfile.BLKTYPE, b"Z"])
def test_a_member_that_is_not_a_file_directory_or_link_is_refused(kind):
    with pytest.raises(ValueError, match="not a file, directory or link"):
        _redact(_archive(_file("odd", type=kind)))


def test_a_sparse_file_becomes_an_ordinary_one():
    # GNU PAX 1.0 sparse: the data starts with a map of the one 4-byte extent at 1024.
    data = b"1\n1024\n4\n".ljust(512, b"\0") + b"end\n"
    headers = {
        "GNU.sparse.major": "1",
        "GNU.sparse.minor": "0",
        "GNU.sparse.name": "data",
        "GNU.sparse.realsize": "1028",
    }
    source = _archive(_file("GNUSparseFile.0/data", data, pax_headers=headers))
    _, found, output = _redact(source)
    assert found["data"][1] == b"\0" * 1024 + b"end\n"
    assert b"GNU.sparse" not in output


_WHOLE = _archive(_file("a.txt", b"a" * 600), _file("b.txt", b"b" * 600)).getvalue()
_SECOND = 512 + 1024  # where b.txt's header starts
_END = 2 * _SECOND  # where the end marker starts


@pytest.mark.parametrize(
    "data",
    [
        b"",
        _WHOLE[:_SECOND] + b"garbage!" * 64 + _WHOLE[_SECOND + 512 :],
        # An empty block where a header was: the members after it must not vanish.
        _WHOLE[:_SECOND] + bytes(512) + _WHOLE[_SECOND + 512 :],
        _WHOLE[:_SECOND] + bytes(1024) + _WHOLE[_SECOND + 1024 :],
        _WHOLE + _WHOLE,
        # Cut in a file, between members, in a header, and at half an end marker.
        _WHOLE[: 512 + 300],
        _WHOLE[:_SECOND],
        _WHOLE[: _SECOND + 100],
        _WHOLE[: _END + 512],
        _WHOLE[: _END + 700],
    ],
    ids=[
        "nothing",
        "damaged header",
        "empty header",
        "empty header and content",
        "two archives",
        "cut in a file",
        "cut between members",
        "cut in a header",
        "half an end marker",
        "cut in the end marker",
    ],
)
@pytest.mark.parametrize("pack", [bytes, gzip.compress], ids=["plain", "gzip"])
def test_a_damaged_or_cut_archive_is_refused(data, pack):
    with pytest.raises(ValueError, match="damaged or ends early"):
        _redact(io.BytesIO(pack(data)))


def test_an_archive_may_end_right_after_its_marker():
    _, found, _ = _redact(io.BytesIO(_WHOLE[: _END + 1024]))
    assert list(found) == ["a.txt", "b.txt"]


def test_a_gzip_stream_that_fails_its_own_check_is_refused():
    packed = gzip.compress(_WHOLE, compresslevel=0)
    changed = packed.replace(b"b" * 600, b"b" * 599 + b"c")
    assert changed != packed
    for data in (changed, packed[:-8], packed[:-1], packed[: len(packed) // 2], packed + b"x"):
        with pytest.raises(ValueError, match="damaged or ends early"):
            _redact(io.BytesIO(data))


def test_a_source_that_cannot_seek_and_reads_short_is_enough():
    class Trickle(io.RawIOBase):
        def __init__(self, data):
            self.data = io.BytesIO(data)

        def readable(self):
            return True

        def readinto(self, buffer):
            return self.data.readinto(memoryview(buffer)[:1000])

    class OneByte(io.BytesIO):
        def read(self, size=-1):
            return super().read(1 if size == 2 else size)

    for source in (io.BufferedReader(Trickle(gzip.compress(_WHOLE))), OneByte(_WHOLE)):
        _, found, _ = _redact(source)
        assert list(found) == ["a.txt", "b.txt"]


_ESCAPES = {
    "plain": str,
    "json": lambda text: json.dumps(text)[1:-1],
    "json unicode": lambda text: json.dumps(text, ensure_ascii=False)[1:-1],
    "json in json": lambda text: json.dumps(json.dumps(text))[3:-3],
    "repr": lambda text: repr(text)[1:-1],
    "ascii": lambda text: ascii(text)[1:-1],
    "bytes repr": lambda text: repr(text.encode())[2:-1],
}
_LINES = {"lf": "\n", "crlf": "\r\n"}


@pytest.mark.parametrize("registered", ["lf-NFC", "crlf-NFD"])
@pytest.mark.parametrize("line", _LINES)
@pytest.mark.parametrize("accents", ["NFC", "NFD"])
@pytest.mark.parametrize("escape", _ESCAPES)
@pytest.mark.parametrize(
    "encoding", ["utf-8", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be", "latin-1"]
)
def test_every_form_of_a_secret_is_found_across_reads(
    monkeypatch, registered, line, accents, escape, encoding
):
    def spell(line, accents):
        return unicodedata.normalize(accents, f'fake "é"{_LINES[line]}second\\line')

    secret = spell(*registered.split("-"))
    text = _ESCAPES[escape](spell(line, accents))
    try:
        form = text.encode(encoding)
    except UnicodeEncodeError:
        pytest.skip("this encoding can't hold this spelling")
    # Reads this short split the form at several places, and the lead moves them.
    monkeypatch.setattr("cayu.vaults.archives._READ_BYTES", 5)
    for lead in range(5):
        content = b"x" * lead + form + b"y"
        source = _archive(_file("a.txt", content))
        if form == text.encode():
            _, found, output = _redact(source, secret)
            assert found["a.txt"][1] == b"x" * lead + REDACTED_SECRET.encode() + b"y"
            assert form not in output
        else:
            with pytest.raises(SecretInBinaryFileError):
                _redact(source, secret)


def test_a_name_that_is_not_utf8_is_checked_and_kept():
    raw = tarfile.TarInfo("caf\udce9")
    _, found, _ = _redact(_archive((raw, b"")))
    assert list(found) == ["caf\udce9"]
    with pytest.raises(ValueError, match="holds a protected secret"):
        _redact(_archive((tarfile.TarInfo(f"\udcff{SECRET}"), b"")))


@pytest.mark.parametrize("record", [{"mtime": "inf"}, {"mtime": "nan"}, {"size": "-5"}])
def test_a_header_with_an_impossible_number_never_passes_quietly(record):
    source = _archive(_file("a.txt", b"clean", pax_headers=record), _file("b.txt", b"kept"))
    try:
        _, found, _ = _redact(source)
    except ValueError:
        return
    assert (found["a.txt"][1], found["b.txt"][1]) == (b"clean", b"kept")


def test_a_secret_the_marker_itself_spells_is_refused():
    with pytest.raises(ValueError, match="could not be removed"):
        _redact(_archive(_file("a.txt", b"one SECRET here")), "SECRET")


def test_an_empty_redactor_copies_the_archive_unchanged():
    destination = io.BytesIO()
    source = _archive(_file("a.txt", b"a"), _file("b.bin", b"\x00"))
    assert redact_tar_stream(source, destination, SecretRedactor()).redacted_paths == ()
    assert destination.getvalue() == source.getvalue()


def test_a_redactor_is_required():
    with pytest.raises(TypeError):
        redact_tar_stream(_archive(), io.BytesIO(), [SECRET])  # type: ignore[arg-type]


@pytest.mark.parametrize("encode", [base64.b64encode, base64.urlsafe_b64encode], ids=["std", "url"])
@pytest.mark.parametrize("line", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("accents", ["NFC", "NFD"])
def test_base64_forms_in_archive_text_files_and_spellings(monkeypatch, encode, line, accents):
    secret = unicodedata.normalize("NFC", 'fake "é"?>\nsecond\\line')
    variant = unicodedata.normalize(accents, f'fake "é"?>{line}second\\line')
    raw = variant.encode("utf-8")
    padded = encode(raw).decode("ascii")
    unpadded = padded.rstrip("=")

    redactor = SecretRedactor(secret).with_base64_forms()
    plain = SecretRedactor(secret)

    # Short reads split encoded forms across chunk boundaries.
    monkeypatch.setattr("cayu.vaults.archives._READ_BYTES", 7)

    # Alone (with and without padding) and at all three offsets inside longer values.
    lines_out = [f"alone={padded}", f"unpadded={unpadded}"]
    expected_inner = []
    for offset in (0, 1, 2):
        longer = encode(b"p" * offset + raw + b"!").decode("ascii")
        start = (8 * offset + 5) // 6
        end = (8 * (offset + len(raw))) // 6
        expected_inner.append(longer[start:end])
        lines_out.append(f"offset{offset}={longer}")
    double_encoded = encode(padded.encode("ascii")).decode("ascii")
    lines_out.append(f"double={double_encoded}")
    body = ("\n".join(lines_out) + "\n").encode("utf-8")

    redacted, found, output = _redact(_archive(_file("repo/notes.txt", body)), redactor=redactor)
    assert redacted == ("repo/notes.txt",)
    text = found["repo/notes.txt"][1].decode("utf-8")
    assert f"alone={REDACTED_SECRET}" in text
    assert f"unpadded={REDACTED_SECRET}" in text
    for inner in expected_inner:
        assert inner not in text
        assert inner.encode("ascii") not in output
    # Double-encoded stays untouched.
    assert f"double={double_encoded}" in text

    # Without with_base64_forms(), the archive is copied unchanged.
    plain_redacted, plain_found, _ = _redact(
        _archive(_file("repo/notes.txt", body)), redactor=plain
    )
    assert plain_redacted == ()
    assert plain_found["repo/notes.txt"][1] == body


@pytest.mark.parametrize("encode", [base64.b64encode, base64.urlsafe_b64encode], ids=["std", "url"])
@pytest.mark.parametrize("offset", [0, 1, 2])
def test_base64_form_in_binary_file_is_refused(encode, offset):
    secret = "binary-secret?>?~value"
    raw = secret.encode("utf-8")
    encoded = (
        encode(b"u" * offset + raw + b"!").decode("ascii")
        if offset
        else encode(raw).decode("ascii")
    )
    redactor = SecretRedactor(secret).with_base64_forms()
    plain = SecretRedactor(secret)

    for payload in (
        b"\x00binary " + encoded.encode("ascii"),
        b"\xff\xfe" + encoded.encode("ascii"),
        encoded.encode("utf-16-le"),
    ):
        with pytest.raises(SecretInBinaryFileError) as raised:
            _redact(_archive(_file("repo/blob.bin", payload)), redactor=redactor)
        assert raised.value.path == "repo/blob.bin"
        assert secret not in str(raised.value)
        assert encoded not in str(raised.value)

        # Without with_base64_forms(), the same binary file is kept unchanged.
        redacted, found, _ = _redact(_archive(_file("repo/blob.bin", payload)), redactor=plain)
        assert redacted == ()
        assert found["repo/blob.bin"][1] == payload


@pytest.mark.parametrize("encode", [base64.b64encode, base64.urlsafe_b64encode], ids=["std", "url"])
def test_base64_form_in_archive_header_is_refused(encode):
    secret = "header-secret?>?~value"
    # Offset 2 inside a longer value (e.g. Basic auth) and alone without padding.
    alone = encode(secret.encode("utf-8")).decode("ascii").rstrip("=")
    embedded = encode(b"user:" + secret.encode("utf-8")).decode("ascii")
    redactor = SecretRedactor(secret).with_base64_forms()
    plain = SecretRedactor(secret)

    for form in (alone, embedded):
        members = (
            _file(f"repo/{form}.txt", b"x"),
            _file("link", type=tarfile.SYMTYPE, linkname=f"/home/{form}"),
            _file("hard", type=tarfile.LNKTYPE, linkname=form),
            _file("owner", b"x", uname=form),
            _file("group", b"x", gname=form),
        )
        for member in members:
            with pytest.raises(ValueError, match="holds a protected secret") as raised:
                _redact(_archive(member), redactor=redactor)
            assert secret not in str(raised.value)
            assert form not in str(raised.value)

        # Without with_base64_forms(), a header holding the encoded form passes unchanged.
        redacted, _, _ = _redact(
            _archive(_file("link", type=tarfile.SYMTYPE, linkname=f"/home/{form}")), redactor=plain
        )
        assert redacted == ()
