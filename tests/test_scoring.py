from vlm_ocr.scoring import score_part1_sample, score_part2_sample


def test_null_does_not_match_invented_value():
    assert score_part1_sample({"name": "invented"}, {"name": None})["score"] == 0.0


def test_table_row_reorder_matches():
    expected = {"items": [{"name": "A", "count": "1"}, {"name": "B", "count": "2"}]}
    actual = {"items": [{"name": "B", "count": "2"}, {"name": "A", "count": "1"}]}
    assert score_part2_sample(actual, expected)["score"] == 1.0


def test_perfect_match_scores_one():
    sample = {"title": "Receipt", "total": "10"}
    assert score_part1_sample(sample, sample)["score"] == 1.0
    assert score_part2_sample(sample, sample)["score"] == 1.0


def test_empty_ground_truth_and_prediction():
    assert score_part1_sample({}, {})["score"] == 1.0
    assert score_part2_sample({}, {})["score"] == 1.0
