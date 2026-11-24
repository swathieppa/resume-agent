import pytest

from app.core.pii import PIIMasker, find_placeholders


def test_email_is_masked_and_restored():
    m = PIIMasker()
    masked = m.mask("Contact jane.doe@example.com today")
    assert masked == "Contact [EMAIL_1] today"
    assert m.restore(masked) == "Contact jane.doe@example.com today"


def test_same_value_gets_same_placeholder():
    m = PIIMasker()
    masked = m.mask("a@x.com and again a@x.com and b@x.com")
    assert masked == "[EMAIL_1] and again [EMAIL_1] and [EMAIL_2]"


@pytest.mark.parametrize(
    "phone", ["555-123-4567", "(555) 123-4567", "+1 555 123 4567", "+44 20 7946 0958", "555.123.4567"]
)
def test_real_phone_formats_are_masked(phone):
    m = PIIMasker()
    assert m.mask(f"Call {phone} now") == "Call [PHONE_1] now"
    assert m.restore(m.mask(f"Call {phone} now")) == f"Call {phone} now"


@pytest.mark.parametrize(
    "text",
    [
        "123456789",  # the false positive from the Enterprise Demo
        "Grew revenue by 1234567 dollars",
        "Worked 2019-2023 at Acme",
        "Served $1,234,567 in sales",
        "Version 3.10.4 released",
        "Processed 10000000 rows",
    ],
)
def test_numbers_that_are_not_phones_are_untouched(text):
    m = PIIMasker()
    assert m.mask(text) == text
    assert not m.masked_anything


def test_ssn_and_url_masked():
    m = PIIMasker()
    masked = m.mask("SSN 123-45-6789, see https://github.com/jane/repo.")
    assert "[SSN_1]" in masked and "[URL_1]" in masked
    # The URL is restored; the SSN is deliberately NEVER restored (it must not reappear in a resume).
    assert m.restore(masked) == "SSN [SSN_1], see https://github.com/jane/repo."


def test_trailing_punctuation_not_swallowed_by_url():
    m = PIIMasker()
    assert m.mask("Visit https://example.com/page.") == "Visit [URL_1]."


def test_nested_data_roundtrip():
    m = PIIMasker()
    data = {"a": ["mail x@y.com", {"b": "call 555-123-4567"}], "n": 5}
    masked = m.mask_data(data)
    assert masked["a"][0] == "mail [EMAIL_1]"
    assert masked["a"][1]["b"] == "call [PHONE_1]"
    assert masked["n"] == 5
    assert m.restore_data(masked) == data


def test_unknown_placeholder_left_alone_and_detectable():
    m = PIIMasker()
    out = m.restore("hello [EMAIL_9]")
    assert out == "hello [EMAIL_9]"
    assert find_placeholders(out) == ["[EMAIL_9]"]


def test_summary_has_counts_not_values():
    m = PIIMasker()
    m.mask("a@x.com b@x.com 555-123-4567")
    assert m.summary() == {"EMAIL": 2, "PHONE": 1}
    assert "a@x.com" not in str(m.summary())


def test_masker_instances_are_isolated():
    a, b = PIIMasker(), PIIMasker()
    a.mask("secret@x.com")
    assert b.restore("[EMAIL_1]") == "[EMAIL_1]"  # b knows nothing about a's data
