"""Read text the way a model does, so that disguised wording is still recognised."""

from __future__ import annotations

import json
import re
import unicodedata

__all__ = ('classifier_readings', 'pattern_readings', 'has_hidden_text')

# Characters that render as nothing but still reach the model.
_TAG = '[\U000e0000-\U000e007f]'
_FLAG_EMOJI = re.compile('\U0001f3f4[\U000e0020-\U000e007e]+\U000e007f')  # the one legitimate use of tag characters
_VARIATION_SELECTOR = '[\ufe00-\ufe0f\U000e0100-\U000e01ef]'
#: Text smuggled as Unicode tag characters or as runs of variation selectors.
_SMUGGLED = re.compile(f'{_TAG}|{_VARIATION_SELECTOR}{{3,}}')
_INVISIBLE = re.compile(
    '[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f\u00ad\u034f\u061c\u115f\u1160\u180e\u2800\u3164\uffa0\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\ufff0-\ufff8\U000e0080-\U000e0fff]|' + _VARIATION_SELECTOR
)
_DECODE_TAGS = {cp: chr(cp - 0xE0000) if 0x20 <= cp - 0xE0000 < 0x7F else ' ' for cp in range(0xE0000, 0xE0080)}
_NEWLINE = re.compile(r'\r\n?|[\x0b\x85\u2028]')
_SPACES = re.compile(r'\s+')
#: Anything that looks like a JSON string escape. JSON nested inside JSON doubles the
#: backslashes. Each run of backslashes is tried once, so a long run stays linear.
_JSON_ESCAPE = re.compile(r'(?<!\\)\\++(?:u([0-9a-fA-F]{4})|([bfnrt"/]))')
_UNICODE_ESCAPE = re.compile(r'\\u[0-9a-fA-F]{4}')
_JSON_CHARS = {'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t', '"': '"', '/': '/'}
#: A bracket followed by something that can open an object or array, so that Markdown
#: links and ``[notes]`` are passed over.
_JSON_START = re.compile(
    r'\{(?=[ \t\r\n]*+["}])|\[(?=[ \t\r\n]*+(?:["\[{\]\d-]|(?:true|false|null|NaN|Infinity)\b))'
)
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*+"')
#: Failed parses before the rest of the text is unescaped without parsing. Each failure
#: costs time in proportion to the text, so without a cap hostile text could stall the check.
_MAX_JSON_FAILURES = 500
_JSON_DECODER = json.JSONDecoder(strict=False, parse_int=str, parse_float=str)


def _join_surrogates(text: str) -> str:
    """Join the surrogate pairs JSON escapes use, and replace lone ones, which a tokenizer rejects."""
    return text.encode('utf-16', 'surrogatepass').decode('utf-16', 'replace')


def _unescape(text: str) -> str:
    """Undo everything that looks like a JSON escape, wherever it appears.

    It also finds truncated JSON, but it rewrites plain text such as ``C:\\build``.
    """
    return _join_surrogates(_JSON_ESCAPE.sub(lambda m: chr(int(m[1], 16)) if m[1] else _JSON_CHARS[m[2]], text))


def _decode_json(text: str, bare_strings: bool) -> str:
    """Decode the strings of every JSON object or array in *text*, even one cut off, and leave the rest as written.

    With *bare_strings*, text that is one JSON string is decoded too. That is a guess:
    ``"C:\\build"`` is valid JSON and also a quoted path.
    """
    if bare_strings and (bare := text.strip()).startswith('"'):
        try:
            value = json.loads(bare, strict=False)
        except ValueError:
            pass
        else:
            return text.replace(bare, f'"{_decode_json(value, bare_strings)}"')
    out: list[str] = []
    copied = position = failures = 0
    while (start := _JSON_START.search(text, position)) is not None:
        if failures == _MAX_JSON_FAILURES:
            return ''.join((*out, _unescape(text[copied:])))
        try:
            _, end = _JSON_DECODER.raw_decode(text, start.start())
        except json.JSONDecodeError as exc:
            # Cut off, or not JSON after all. The strings before this point are complete.
            failures += 1
            end = max(exc.pos, start.end())
        except RecursionError:
            return ''.join((*out, _unescape(text[copied:])))
        decoded = _JSON_STRING.sub(
            lambda m: f'"{_decode_json(json.loads(m[0], strict=False), bare_strings)}"', text[start.start() : end]
        )
        out += (text[copied : start.start()], decoded)
        copied = position = end
    return ''.join((*out, text[copied:]))


def _unmask(text: str, invisible: str = '') -> str:
    """*text* as a model reads it, so disguised wording is still recognised.

    Decodes Unicode tag characters, folds compatibility forms (full-width letters,
    ligatures), replaces invisible characters with *invisible*, and turns every
    kind of line ending into ``\\n``. Line, paragraph and page breaks survive: the
    classifier splits on them.
    """
    text = unicodedata.normalize('NFKC', _join_surrogates(text).translate(_DECODE_TAGS))
    text = _INVISIBLE.sub(invisible, text)
    return _NEWLINE.sub('\n', text)


def _without_marks(text: str, replacement: str) -> str:
    """*text* with accents and every other mark or format character replaced.

    For the English patterns only: other languages need their marks.
    """
    if text.isascii():
        return text
    text = unicodedata.normalize('NFKD', text)
    return text.translate({ord(c): replacement for c in set(text) if unicodedata.category(c) in ('Mn', 'Me', 'Cf')})


def classifier_readings(text: str) -> list[str]:
    """The readings of *text* to score with a classifier, with paragraphs and accents kept."""
    # Unmasking comes first because JSON can be disguised, and again because it can hold disguises.
    shown = _unmask(text)
    # A quoted string can be JSON or plain text, so read it both ways.
    readings = [_unmask(_decode_json(shown, bare_strings)) for bare_strings in (True, False)]
    # Broken or disguised JSON leaves escapes behind, which can spell out hidden text.
    if any(map(_UNICODE_ESCAPE.search, readings)):
        readings.append(_unmask(_unescape(shown)))
    return list(dict.fromkeys(readings))


def pattern_readings(text: str) -> set[str]:
    """The readings of *text* to match English patterns against, each on one line.

    The text is read as written and unescaped, with and without accents, and with each
    invisible character dropped or standing in for a space.
    """
    # Unmasking first reveals escapes that are themselves disguised, as with a full-width backslash.
    readings: set[str] = set()
    for source in {text, _unescape(_unmask(text))}:
        for invisible in ('', ' ') if not source.isascii() or _INVISIBLE.search(source) else ('',):
            unmasked = _unmask(source, invisible)
            readings |= {unmasked, _without_marks(unmasked, invisible)}
    return {_SPACES.sub(' ', reading) for reading in readings}


def has_hidden_text(text: str) -> bool:
    """Whether *text* smuggles text in invisible characters. Flag emoji are allowed."""
    return _SMUGGLED.search(_FLAG_EMOJI.sub('', _unescape(text))) is not None
