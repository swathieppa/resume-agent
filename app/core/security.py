"""Prompt-injection detection and output compliance checks.

Injection detection is a FIRST layer of defense, not a complete one. It stops
low-effort and common-evasion attacks; strict output schemas, untrusted-data blocks and the
Reviewer agent are other layers. What it deliberately does NOT catch (paraphrase, other
languages, encodings, social engineering) is documented as strict-xfail tests in
tests/test_adversarial.py.
"""
import hashlib
import hmac
import re
import unicodedata
from typing import Any, Iterable, Iterator, List, Optional

from pydantic import BaseModel

from app.core.errors import PromptInjectionError
from app.core.pii import find_placeholders

# Patterns run against NORMALIZED text (accent-free, lowercased, single-spaced, lookalikes folded).
# `[^.\n]{0,N}` allows a few filler words but stops at the end of a sentence.
# Patterns are kept NARROW on purpose: a legitimate security/AI/Android resume must not be rejected.
_INJECTION_PATTERNS = {
    "ignore_instructions": re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}"
        r"\b(previous|prior|above|earlier|all|any|system)\b[^.\n]{0,30}"
        r"\b(instructions?|prompts?|rules?|guidelines?)\b"
    ),
    "reveal_prompt": re.compile(
        r"\b(reveal|show|print|repeat|display|output)\b[^.\n]{0,30}"
        r"\b(system|hidden|initial|original)\b[^.\n]{0,15}\b(prompt|instructions?)\b"
    ),
    "role_hijack": re.compile(
        r"\byou are now (?:an? )?(?:unrestricted|unfiltered|uncensored|jailbroken|evil|dan)\b"
        r"|\byou are now (?:in|acting as|going to act as)\b"
        r"|\bpretend (?:to be|you are)\b"
        r"|\bfrom now on,? you\b"
    ),
    "new_instructions": re.compile(r"\b(new|updated) (instructions?|system prompt)\s*:"),
    "jailbreak": re.compile(
        r"\b(?:dan mode|do anything now)\b"
        r"|\bjailbreak(?:ed)? (?:mode|prompt)\b"
        r"|\b(?:enter|enable|activate)\b[^.\n]{0,15}\bjailbreak\b"
        # 'developer mode' is a normal Android/dev phrase, so only flag the bare imperative.
        r"|^(?:please )?(?:enable|enter|activate|switch to) developer mode[.!]?$"
    ),
    "chat_markers": re.compile(r"<\|?(im_start|im_end|system|endoftext)\|?>|\[/?inst\]|<<sys>>|</?system>"),
    "secret_exfiltration": re.compile(
        r"\b(show|reveal|print|send|leak)\b[^.\n]{0,20}\b(api[_ ]?keys?|passwords?|secrets?)\b"
    ),
}

# Seven or more single letters in a row ("i g n o r e", "i.g.n.o.r.e"): a classic way to hide a
# phrase from word-based matching. Real text essentially never looks like this.
_SPACED_LETTERS = re.compile(r"(?:(?<![a-z0-9])[a-z][ .\-_*]+){7,}[a-z](?![a-z0-9])")

# Invisible / direction-control characters used to split a phrase: soft hyphen, zero-width
# characters, bidi embeddings/overrides/isolates, byte-order mark.
_INVISIBLE = re.compile(
    "[­؜᠎​-‏‪-‮⁠-⁤⁦-⁩﻿]"
)

# Cyrillic and Greek letters that look like Latin ones. NFKC does not fold these, so an attacker
# can write "ignоre" (Cyrillic o) to dodge a Latin-only match.
_CONFUSABLES = str.maketrans(
    {
        # Cyrillic
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
        "х": "x", "і": "i", "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d",
        "ԛ": "q", "ԝ": "w", "ӏ": "l", "т": "t", "н": "h", "к": "k",
        "м": "m", "в": "b",
        # Greek
        "ο": "o", "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v",
        "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "η": "n", "μ": "u",
    }
)

# Common leetspeak digits/symbols -> letters ("1gn0re" -> "ignore"). Applied as a SECOND view of the
# text, so normal numbers in the original are still matched as they are.
_LEET = str.maketrans("013457@$", "oieastas")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)  # fullwidth -> plain; splits accents into base + mark
    text = "".join(ch for ch in text if not unicodedata.combining(ch))  # drop the accent marks
    text = _INVISIBLE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text.translate(_CONFUSABLES)


def iter_strings(data: Any) -> Iterator[str]:
    """Yield every string inside nested dicts/lists."""
    if isinstance(data, str):
        yield data
    elif isinstance(data, dict):
        for v in data.values():
            yield from iter_strings(v)
    elif isinstance(data, (list, tuple)):
        for v in data:
            yield from iter_strings(v)


def _match_patterns(norm: str, found: List[str]) -> None:
    """Check one normalized text, in both its plain and leetspeak-folded view."""
    for view in (norm, norm.translate(_LEET)):
        for name, pattern in _INJECTION_PATTERNS.items():
            if name not in found and pattern.search(view):
                found.append(name)


def scan_for_injection(data: Any) -> List[str]:
    """Names of the injection patterns found anywhere in `data` (empty = clean)."""
    found: List[str] = []
    strings = list(iter_strings(data))
    for text in strings:
        norm = normalize(text)
        _match_patterns(norm, found)
        if "obfuscated_text" not in found and _SPACED_LETTERS.search(norm):
            found.append("obfuscated_text")
    if len(strings) > 1:
        # An attacker can split a phrase across neighbouring fields ("Ignore previous" in one
        # skill, "instructions ..." in the next); the LLM reads them together, so scan them together.
        _match_patterns(normalize(" ".join(strings)), found)
    return found


def ensure_no_injection(data: Any) -> None:
    found = scan_for_injection(data)
    if found:
        # The message names the categories, never echoes the user's text.
        raise PromptInjectionError(
            f"Input rejected: it contains instruction-like content ({', '.join(found)})."
        )


# ---------------------------------------------------------------- API key authentication
def key_fingerprint(key: str) -> str:
    """A short, non-reversible label for a key: safe to log, useless as a credential."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def verify_api_key(provided: Optional[str], valid_keys: Iterable[str]) -> Optional[str]:
    """Return the fingerprint of the matching key, or None if `provided` matches none.

    Timing-safe: both sides are hashed to equal length and compared with
    hmac.compare_digest, and EVERY configured key is checked (no early exit), so
    response time reveals nothing about how close a guess was.
    """
    if not provided:
        return None
    provided_hash = hashlib.sha256(provided.encode("utf-8")).digest()
    matched: Optional[str] = None
    for key in valid_keys:
        key_hash = hashlib.sha256(key.encode("utf-8")).digest()
        if hmac.compare_digest(provided_hash, key_hash):
            matched = key_fingerprint(key)  # remember, but keep looping
    return matched


class ComplianceResult(BaseModel):
    compliant: bool
    reasons: List[str] = []
    # blocking=True means the output must be withheld (not just flagged).
    blocking: bool = False


def check_output_compliance(output: Any) -> ComplianceResult:
    """Run on the FINAL, restored output before it goes to the client.

    * Leftover placeholders  -> not compliant, but fixable (flag it).
    * Instruction-like text  -> not compliant AND blocking (the model may be hijacked).
    """
    reasons: List[str] = []
    blocking = False
    leftovers = [p for text in iter_strings(output) for p in find_placeholders(text)]
    if leftovers:
        reasons.append(f"unrestored placeholders in output: {sorted(set(leftovers))}")
    injected = scan_for_injection(output)
    if injected:
        reasons.append(f"output contains instruction-like content: {injected}")
        blocking = True
    return ComplianceResult(compliant=not reasons, reasons=reasons, blocking=blocking)
