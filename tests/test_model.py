import pytest


@pytest.mark.skip(reason="🎯 TODO: implement once build_model() works")
def test_model_output_dimension():
    raise NotImplementedError


@pytest.mark.skip(reason="🎯 TODO: implement once build_model(freeze_backbone=True) works")
def test_backbone_is_frozen():
    raise NotImplementedError


@pytest.mark.skip(reason="🎯 TODO: implement once save_model/load_model work")
def test_save_and_load_roundtrip(tmp_path):
    raise NotImplementedError


@pytest.mark.skip(reason="🎯 TODO: implement once predict_image() works")
def test_predict_image_returns_topk():
    raise NotImplementedError
