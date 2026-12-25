"""Shared finite producer retention and mandatory control bounds."""

from cayu.collaboration._contracts import MAX_EXCHANGED_TEXT_BYTES

MAX_OUTPUT_DESTINATIONS = 16
MAX_OUTPUT_BYTES = MAX_EXCHANGED_TEXT_BYTES
MAX_OUTPUT_PROGRESS = 64


def supports_peer_delivery(store) -> bool:
    """Declared receiving protocol only; not authenticated append/cleanup evidence."""
    version = store.peer_content_version
    return type(version) is int and version == 1
