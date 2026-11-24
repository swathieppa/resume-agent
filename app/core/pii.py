"""PII masking and restoring.

Flow:  original text --mask--> "[EMAIL_1] ..." --(LLM sees this)--> --restore--> original values.

A PIIMasker instance is created PER REQUEST and holds the placeholder->value
mapping in memory only. Never log or persist `_values`.

Two policies:
  * CONTACT-STYLE values (email, phone, links) are masked for the LLM and RESTORED afterwards:
    they are the candidate's own details and a resume legitimately contains them.
  * SENSITIVE values (SSN, card numbers, dates of birth) are masked and NEVER restored. They do not
    belong on a resume, so the placeholder stays visible, the output safety check flags it, and
    the pipeline warns the user.
"""
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

NEVER_RESTORE = {"SSN", "CARD", "DOB"}

_SOCIAL_HOSTS = (
    r"(?:linkedin|github|gitlab|bitbucket|twitter|facebook|instagram|medium|behance|dribbble|kaggle|stackoverflow)"
    r"\.(?:com|io|org)"
)
_URL_END = r"[^\s<>\"'.,;:)\]]"  # a link never ends in trailing punctuation


def _digits(text: str) -> str:
    return "".join(c for c in text if c.isdigit())


def _luhn_valid(text: str) -> bool:
    """Real card numbers (13-19 digits) pass the Luhn checksum; random long numbers usually fail."""
    digits = _digits(text)
    if not 13 <= len(digits) <= 19:
        return False
    total, double = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total, double = total + d, not double
    return total % 10 == 0


def _plausible_phone(text: str) -> bool:
    return 7 <= len(_digits(text)) <= 15  # E.164 allows at most 15 digits


# (label, regex, optional validator). Order matters: earlier patterns win if two could match.
_PATTERNS: List[Tuple[str, "re.Pattern[str]", Optional[Callable[[str], bool]]]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+'-]*@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), None),
    (
        "URL",
        re.compile(
            rf"(?:https?://|www\.)[^\s<>\"']*{_URL_END}"
            # common profile links written without a scheme: linkedin.com/in/jane, github.com/jane
            rf"|(?<![@\w./-])(?:[a-z0-9-]+\.)*{_SOCIAL_HOSTS}/[^\s<>\"']*{_URL_END}",
            re.IGNORECASE,
        ),
        None,
    ),
    ("CARD", re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])"), _luhn_valid),
    ("SSN", re.compile(r"(?<!\d)\d{3}[- ]\d{2}[- ]\d{4}(?!\d)"), None),
    (
        "DOB",
        re.compile(
            r"\b(?:dob|d\.o\.b\.?|date of birth|born)\s*[:\-]?\s*\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b",
            re.IGNORECASE,
        ),
        None,
    ),
    (
        "PHONE",
        re.compile(
            # US-style: needs separators or parentheses, e.g. 555-123-4567, (555) 123-4567
            r"(?<![\w.])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\w)"
            # International: must start with '+', groups of 1-5 digits, 7-15 digits in total
            r"|(?<![\w.])\+\d{1,3}(?:[\s.-]?\(?\d{1,5}\)?){2,6}(?!\w)"
        ),
        _plausible_phone,
    ),
]

_PLACEHOLDER_RE = re.compile(r"\[(?:EMAIL|URL|CARD|SSN|DOB|PHONE)_\d+\]")


def find_placeholders(text: str) -> List[str]:
    """Placeholders still present in text (after restore, there should be none)."""
    return _PLACEHOLDER_RE.findall(text)


class PIIMasker:
    def __init__(self) -> None:
        self._values: Dict[str, str] = {}  # "[EMAIL_1]" -> "jane@x.com"
        self._reverse: Dict[str, str] = {}  # "jane@x.com" -> "[EMAIL_1]"
        self._counters: Dict[str, int] = {}

    # ----- masking -----
    def _placeholder_for(self, label: str, original: str) -> str:
        if original in self._reverse:  # same value -> same placeholder
            return self._reverse[original]
        self._counters[label] = self._counters.get(label, 0) + 1
        placeholder = f"[{label}_{self._counters[label]}]"
        self._values[placeholder] = original
        self._reverse[original] = placeholder
        return placeholder

    def mask(self, text: str) -> str:
        for label, pattern, validator in _PATTERNS:

            def replace(match, label=label, validator=validator):
                original = match.group(0)
                if validator is not None and not validator(original):
                    return original  # looked like one, but isn't (e.g. a long number failing Luhn)
                return self._placeholder_for(label, original)

            text = pattern.sub(replace, text)
        return text

    def mask_data(self, data: Any) -> Any:
        """Mask every string inside nested dicts/lists (dict keys are left alone)."""
        if isinstance(data, str):
            return self.mask(data)
        if isinstance(data, list):
            return [self.mask_data(x) for x in data]
        if isinstance(data, dict):
            return {k: self.mask_data(v) for k, v in data.items()}
        return data

    # ----- restoring -----
    def restore(self, text: str) -> str:
        # One pass. Unknown placeholders and NEVER_RESTORE ones are left as-is, so the
        # compliance check can flag them.
        def replace(match):
            placeholder = match.group(0)
            if placeholder[1:].split("_")[0] in NEVER_RESTORE:
                return placeholder
            return self._values.get(placeholder, placeholder)

        return _PLACEHOLDER_RE.sub(replace, text)

    def restore_data(self, data: Any) -> Any:
        if isinstance(data, str):
            return self.restore(data)
        if isinstance(data, list):
            return [self.restore_data(x) for x in data]
        if isinstance(data, dict):
            return {k: self.restore_data(v) for k, v in data.items()}
        return data

    # ----- safe to log: counts only, never values -----
    def summary(self) -> Dict[str, int]:
        return dict(self._counters)

    @property
    def masked_anything(self) -> bool:
        return bool(self._values)
