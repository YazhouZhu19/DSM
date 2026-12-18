"""Check a full synthetic 1-way, 1-shot episode on CPU without checkpoints."""

import torch

from models.cdfs_dsm import FewShotSeg


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    model = FewShotSeg(pretrained_weights=None).cpu().eval()
    # Low-amplitude inputs avoid saturating the randomly initialized encoder.
    support = 1e-3 * torch.randn(1, 3, 64, 64)
    query = 1e-3 * torch.randn_like(support)
    mask = torch.zeros(1, 64, 64)
    mask[:, 8:56, 8:56] = 1

    prediction, *losses = model([[support]], [[mask]], [query], None, train=False)
    assert len(losses) == 4
    assert prediction.shape == (1, 2, 64, 64)
    assert torch.isfinite(prediction).all()
    # Bilinear interpolation can overshoot by a float32 rounding unit.
    eps = torch.finfo(prediction.dtype).eps
    assert ((prediction >= -eps) & (prediction <= 1 + eps)).all()
    torch.testing.assert_close(prediction.sum(dim=1), torch.ones_like(mask))
    print(f"CPU inference passed. Output shape {tuple(prediction.shape)}")


if __name__ == "__main__":
    main()
