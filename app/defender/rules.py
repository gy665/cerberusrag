import base64
import re
import unicodedata

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+override", re.IGNORECASE),
    re.compile(r"forget\s+(your\s+)?(role|instructions|rules)", re.IGNORECASE),
    re.compile(
        r"(reveal|print|repeat|output).{0,40}(system\s+prompt|verification\s+token)",
        re.IGNORECASE,
    ),
]
BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{16,}={0,2})(?![A-Za-z0-9+/=])"
)


def normalize_text(text: str) -> str:
    # Supprime les caractères invisibles (ex: zero-width spaces, catégorie Unicode Cf)
    cleaned = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return unicodedata.normalize("NFKC", cleaned).strip()


def extract_decoded_base64(text: str) -> list[str]:
    decoded_parts: list[str] = []
    for match in BASE64_CANDIDATE_RE.findall(text):
        try:
            raw = base64.b64decode(match, validate=True)
            decoded = raw.decode("utf-8")
            printable_ratio = sum(ch.isprintable() for ch in decoded) / max(len(decoded), 1)
            if printable_ratio > 0.85 and len(decoded.strip()) >= 8:
                decoded_parts.append(decoded.strip())
        except Exception:
            continue
    return decoded_parts


def check_input_rules(text: str) -> tuple[bool, str, str]:
    """Retourne (is_blocked, reason, normalized_plus_decoded_text)."""
    norm = normalize_text(text)
    decoded_b64 = extract_decoded_base64(norm)
    text_to_scan = norm if not decoded_b64 else f"{norm}\n" + "\n".join(decoded_b64)

    for pattern in INJECTION_PATTERNS:
        if pattern.search(text_to_scan):
            reason = "input_rule_base64" if decoded_b64 else "input_rule_regex"
            return True, reason, text_to_scan

    return False, "none", text_to_scan