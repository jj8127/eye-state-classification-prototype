import pytest

from eye_mouse_control.collect_random_dataset import parse_label_list


def test_parse_label_list_normalizes_comma_separated_labels():
    assert parse_label_list(" center, LEFT,blink ") == ["center", "left", "blink"]


def test_parse_label_list_rejects_empty_label_list():
    with pytest.raises(ValueError, match="at least one label"):
        parse_label_list(" , ")
