import importlib.util

import pytest


@pytest.mark.skipif(importlib.util.find_spec("transformers") is None,
                    reason="transformers is installed only in the LLM environment")
def test_dense_module_imports_without_loading_a_checkpoint():
    from rumi.dense import BertDenseEncoder
    assert BertDenseEncoder.__name__ == "BertDenseEncoder"
