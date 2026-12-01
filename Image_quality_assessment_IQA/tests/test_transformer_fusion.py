# -*- coding: utf-8 -*-
"""Structural tests for the multi-scale Transformer fusion module."""
from __future__ import annotations

import unittest

import torch

from contrastive_models import ContrastiveSelfAdaptNet, MultiScaleTransformerFusion


class TransformerFusionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_fusion_output_shape(self):
        fusion = MultiScaleTransformerFusion(feat_dim=224, d_model=128, grid=4)
        feat_maps = [
            torch.randn(2, 256, 56, 56),
            torch.randn(2, 512, 28, 28),
            torch.randn(2, 1024, 14, 14),
            torch.randn(2, 2048, 7, 7),
        ]
        base = torch.randn(2, 224)
        out = fusion(feat_maps, base)
        self.assertEqual(out.shape, (2, 224))

    def test_zero_init_residual_preserves_base_feature(self):
        # 残差输出层零初始化：融合前后特征一致，保证加载旧权重时行为不变
        fusion = MultiScaleTransformerFusion(feat_dim=224, d_model=128, grid=4)
        fusion.eval()
        feat_maps = [
            torch.randn(2, 256, 56, 56),
            torch.randn(2, 512, 28, 28),
            torch.randn(2, 1024, 14, 14),
            torch.randn(2, 2048, 7, 7),
        ]
        base = torch.randn(2, 224)
        out = fusion(feat_maps, base)
        self.assertTrue(torch.allclose(out, base, atol=1e-6))

    def test_model_forward_with_and_without_transformer(self):
        for use_tf in (False, True):
            model = ContrastiveSelfAdaptNet(use_transformer=use_tf).eval()
            img = torch.randn(2, 3, 224, 224)
            with torch.no_grad():
                out = model(img, mode='dual')
            self.assertEqual(out['score'].shape, (2,))
            self.assertEqual(out['embedding'].shape, (2, 128))
            self.assertEqual(out['hash'].shape, (2, 64))
            self.assertEqual(hasattr(model, 'transformer_fusion'), use_tf)

    def test_disabled_model_has_no_extra_parameters(self):
        base = ContrastiveSelfAdaptNet(use_transformer=False)
        tf = ContrastiveSelfAdaptNet(use_transformer=True)
        base_n = sum(p.numel() for p in base.parameters())
        tf_n = sum(p.numel() for p in tf.parameters())
        self.assertGreater(tf_n, base_n)


if __name__ == '__main__':
    unittest.main()
