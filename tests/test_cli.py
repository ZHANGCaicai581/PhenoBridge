import pytest

from phenobridge.cli import build_template_config, config_from_dict


def test_template_config_contains_required_keys():
    template = build_template_config()
    assert template["results_dir"] == "./phenobridge_run"
    assert template["task_type"] == "binary"
    assert "bulk_csv" in template
    assert "sc_h5ad" in template


def test_unknown_key_is_rejected():
    template = build_template_config()
    template["not_a_real_key"] = 123
    with pytest.raises(ValueError):
        config_from_dict(template)
