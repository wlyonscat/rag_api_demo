"""Sliding-window text chunking with word-boundary alignment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    text: str
    start_offset: int
    end_offset: int
    chunk_index: int


def sliding_window(
    text: str,
    window_size: int = 2048,
    overlap_size: int = 128,
) -> list[TextChunk]:
    """Split text into overlapping chunks, aligned to word boundaries."""
    text = text.strip()
    if not text:
        return []

    segments: list[TextChunk] = []
    start = 0
    text_len = len(text)
    step = window_size - overlap_size
    chunk_index = 0

    while start < text_len:
        end = min(start + window_size, text_len)
        slice_text = text[start:end]

        # Trim to word boundaries except at document edges
        leading_trim = slice_text.find(" ") + 1 if start > 0 else 0
        trailing_trim = slice_text.rfind(" ") if end < text_len else len(slice_text)

        segment = slice_text[leading_trim:trailing_trim].strip()
        start_index = start + leading_trim
        end_index = start_index + len(segment)

        if segment:
            segments.append(
                TextChunk(
                    text=segment,
                    start_offset=start_index,
                    end_offset=end_index,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

        if end >= text_len:
            break
        start += step

    return segments
