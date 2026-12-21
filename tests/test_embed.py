"""embed 模块测试：归一化、版本兼容、文本/图片编码的各分支。"""
import numpy as np
import pytest
import torch
from PIL import Image

from mmrag import config, embed


class TestNormalize:
    def test_normalizes_to_unit_length(self):
        v = embed._normalize(np.array([[3.0, 4.0]]))
        assert v.shape == (1, 2)
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, rtol=1e-6)

    def test_zero_vector_stays_zero_no_nan(self):
        v = embed._normalize(np.zeros((1, 4)))
        assert not np.isnan(v).any()
        assert np.allclose(v, 0.0)


class TestFeatureTensor:
    def test_returns_tensor_directly(self):
        t = torch.ones((2, 512))
        assert embed._feature_tensor(t) is t

    def test_takes_pooler_output(self):
        out = type("Out", (), {"pooler_output": torch.ones((2, 512))})()
        result = embed._feature_tensor(out)
        assert result.shape == (2, 512)

    def test_takes_text_embeds(self):
        out = type("Out", (), {"text_embeds": torch.ones((1, 512))})()
        assert embed._feature_tensor(out).shape == (1, 512)

    def test_takes_image_embeds(self):
        out = type("Out", (), {"image_embeds": torch.ones((1, 512))})()
        assert embed._feature_tensor(out).shape == (1, 512)

    def test_falls_back_to_hidden_state_mean(self):
        # shape (2, 2, 2)：每个样本 2 个 token，按 token 维取均值
        hidden = torch.tensor([[[1.0, 3.0], [3.0, 7.0]],
                               [[5.0, 7.0], [7.0, 9.0]]])
        out = type("Out", (), {"last_hidden_state": hidden})()
        result = embed._feature_tensor(out)
        np.testing.assert_allclose(result.numpy(), [[2.0, 5.0], [6.0, 8.0]])

    def test_unsupported_output_raises(self):
        with pytest.raises(TypeError):
            embed._feature_tensor(object())


class TestEmbedTexts:
    def test_single_string(self, fake_model):
        v = embed.embed_texts("你好")
        assert v.shape == (1, config.VECTOR_SIZE)
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, rtol=1e-6)

    def test_list_of_texts(self, fake_model):
        v = embed.embed_texts(["a", "b", "c"])
        assert v.shape == (3, config.VECTOR_SIZE)

    def test_empty_list(self, fake_model):
        v = embed.embed_texts([])
        assert v.shape == (0, config.VECTOR_SIZE)


class TestEmbedImages:
    def test_empty_list_skips_model(self, fake_model):
        v = embed.embed_images([])
        assert v.shape == (0, config.VECTOR_SIZE)

    def test_single_image(self, fake_model):
        v = embed.embed_images(Image.new("RGB", (8, 8), "red"))
        assert v.shape == (1, config.VECTOR_SIZE)

    def test_multiple_images_converts_mode(self, fake_model):
        imgs = [Image.new("L", (8, 8), 128), Image.new("RGBA", (8, 8), (1, 2, 3, 4))]
        v = embed.embed_images(imgs)
        assert v.shape == (2, config.VECTOR_SIZE)

    def test_convenience_wrappers(self, fake_model):
        assert embed.embed_text("hi").shape == (config.VECTOR_SIZE,)
        assert embed.embed_image(Image.new("RGB", (8, 8))).shape == (config.VECTOR_SIZE,)
