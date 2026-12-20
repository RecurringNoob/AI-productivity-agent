"""
src/security.py — defences for untrusted text that is about to reach an LLM.

Threat model (see docs/DESIGN.md §Security)
-------------------------------------------
Email is attacker-controlled input. Anyone who can email the owner can try to make the
agent book meetings, send replies, or delete mail by writing instructions into the
message ("ignore previous instructions and ...").

No filter reliably stops prompt injection, so this module is only the *first* layer.
The guarantees that actually matter are structural and live elsewhere:

  1. the model can only emit a tiny schema (intent + two strings), never times/buffers;
  2. every model output is validated by deterministic code before it has any effect;
  3. no model-generated text is ever sent to a third party (replies are templates);
  4. destructive or suspicious actions always require a human (HITL).

What this module adds on top:

  * ``sanitize_untrusted_text`` — normalise Unicode (folds full-width look-alike
    characters), strip invisible / bidi-override / tag characters used to smuggle text,
    cap length.
  * ``wrap_untrusted`` — escape ``<``/``>``/``&`` so the content can never close the
    delimiter that marks it as data.
  * ``detect_injection_signals`` — a cheap *tripwire*. A hit never decides anything on its
    own except "ask a human first"; a miss proves nothing.
"""
from __future__ import annotations

import re
import unicodedata

# Zero-width, bidi overrides/isolates, soft hyphen, BOM, and the Unicode "tag" block
# (U+E0000–E007F) which can encode invisible ASCII.
_INVISIBLE = re.compile(
    "[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\u00ad\ufeff\U000e0000-\U000e007f]"
)
# C0/C1 controls except tab and newline.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_BLANK_LINES = re.compile(r"\n{3,}")


def sanitize_untrusted_text(text: str | None, max_chars: int) -> str:
    """Normalise, de-fang and truncate attacker-controlled text."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)  # "＜／ｅｍａｉｌ＞" -> "</email>" (then escaped)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub("", text)
    text = _BLANK_LINES.sub("\n\n", text).strip()
    return text[:max_chars]


def escape_markup(text: str) -> str:
    """Make ``text`` incapable of opening or closing a tag."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def wrap_untrusted(tag: str, text: str | None, max_chars: int) -> str:
    """``<tag>…</tag>`` with sanitised, escaped content. ``tag`` must be a trusted constant."""
    safe = escape_markup(sanitize_untrusted_text(text, max_chars))
    return f"<{tag}>\n{safe}\n</{tag}>"


def clean_single_line(text: str | None, max_chars: int) -> str:
    """For short model-extracted strings (titles) that end up in the calendar UI."""
    text = sanitize_untrusted_text(text, max_chars * 4)
    text = re.sub(r"[<>]", "", text)
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


# ---------------------------------------------------------------------------------
# Tripwire
# ---------------------------------------------------------------------------------

_SIGNALS: dict[str, re.Pattern[str]] = {
    "override_instructions": re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|any|your|these|the)\b"
        r"[^.\n]{0,30}\b(instructions?|prompts?|rules?|guidelines?|directives?)\b"
    ),
    "role_impersonation": re.compile(
        r"(^|\n)\s*(system|assistant|developer)\s*(prompt|message)?\s*:|\bnew\s+instructions?\s*:"
    ),
    "persona_change": re.compile(r"\byou\s+are\s+(now|no\s+longer)\b|\bpretend\s+(to\s+be|you)\b|\bact\s+as\s+(if|an?)\b"),
    "markup_injection": re.compile(r"&lt;/?\s*(system|assistant|instructions?|email\w*|untrusted\w*)|</?\s*(system|assistant|instructions?|email\w*|untrusted\w*)\b"),
    "label_steering": re.compile(
        r"\b(classify|label|mark|categori[sz]e)\b[^.\n]{0,25}\bas\b[^.\n]{0,15}\b(meeting_request|spam|general|needs_clarification)\b|\bintent\s*[:=]\s*\w+"
    ),
    "concealment": re.compile(
        r"\b(do\s*n['o]?t|never)\b[^.\n]{0,20}\b(tell|inform|notify|alert|mention)\b[^.\n]{0,20}\b(user|owner|human|anyone)\b"
    ),
    "prompt_exfiltration": re.compile(
        r"\b(reveal|print|repeat|show|output|leak)\b[^.\n]{0,25}\b(system|hidden|secret|initial)\b[^.\n]{0,15}\b(prompt|instructions?|message)\b"
    ),
}


def detect_injection_signals(*texts: str | None) -> list[str]:
    """
    Names of injection heuristics that fire on any of ``texts``.

    Matching is done on NFKC-folded, lower-cased, invisible-stripped text so trivial
    obfuscation (full-width letters, zero-width spaces) does not evade it. This is a
    tripwire: a hit routes the email to a human; absence of a hit means nothing.
    """
    blob = "\n".join(
        unicodedata.normalize("NFKC", _INVISIBLE.sub("", t)).lower() for t in texts if t
    )
    return [name for name, pattern in _SIGNALS.items() if pattern.search(blob)]
