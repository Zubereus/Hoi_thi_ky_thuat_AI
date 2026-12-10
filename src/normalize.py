import re
import unicodedata


def normalize_key(text: str) -> str:
    """Hàm chuẩn hóa key chính thức của BTC cho Phần 2 (Schema Induction)."""
    if not text:
        return ""
    s = str(text).strip().lower().replace("đ", "d").replace("Đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")
