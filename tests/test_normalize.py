from vlm_ocr.normalize import normalize_key


def test_vietnamese_contact_label():
    assert normalize_key("SĐT liên hệ:") == "sdt_lien_he"


def test_vietnamese_publisher_label():
    assert normalize_key("Đơn vị phát hành (VN)") == "don_vi_phat_hanh_vn"
