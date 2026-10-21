import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("segmentation_models_pytorch")

from mrz.detect.losses import BceDiceLoss  # noqa: E402
from mrz.detect.model import DetModelConfig, build_detector, count_parameters  # noqa: E402

pytestmark = pytest.mark.slow


def test_dinov2_s_matches_the_paper_size_and_freezes_the_backbone() -> None:
    model = build_detector(DetModelConfig(arch="dinov2_s", pretrained=False))
    # Paper: 23.4M parameters in total, 1.36M trainable.
    assert 23.3e6 < count_parameters(model) < 23.5e6
    assert 1.30e6 < count_parameters(model, trainable_only=True) < 1.40e6
    model.train()
    assert model.head.training and not model.backbone.training


@pytest.mark.parametrize(
    ("arch", "size"), [("dinov2_s", 112), ("mnv3_unet", 64)], ids=["dinov2_s", "mnv3_unet"]
)
def test_forward_shape_and_gradients(arch: str, size: int) -> None:
    model = build_detector(DetModelConfig(arch=arch, input_size=size, pretrained=False)).train()
    x = torch.rand(2, 3, size, size) * 255
    out = model(x)
    assert out.shape == (2, 1, size, size)
    out.mean().backward()
    for name, param in model.named_parameters():
        assert (param.grad is not None) == param.requires_grad, name


def test_input_size_must_fit_the_stride() -> None:
    with pytest.raises(ValueError, match="divisible by 14"):
        DetModelConfig(arch="dinov2_s", input_size=512)
    with pytest.raises(ValueError, match="divisible by 32"):
        DetModelConfig(arch="mnv3_unet", input_size=518)


def test_unet_is_gray_invariant_to_colour_permutations_of_gray_input() -> None:
    model = build_detector(DetModelConfig(arch="mnv3_unet", input_size=64, pretrained=False))
    model.eval()
    gray = torch.rand(1, 1, 64, 64) * 255
    with torch.no_grad():
        a = model(gray.expand(1, 3, 64, 64))
        b = model(gray.expand(1, 3, 64, 64).flip(1))
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize(
    ("arch", "size", "steps"),
    [("dinov2_s", 56, 80), ("mnv3_unet", 64, 40)],
    ids=["dinov2_s", "mnv3_unet"],
)
def test_overfits_one_batch(arch: str, size: int, steps: int) -> None:
    torch.manual_seed(0)
    model = build_detector(DetModelConfig(arch=arch, input_size=size, pretrained=False)).train()
    images = torch.rand(2, 3, size, size) * 255
    target = torch.zeros(2, 1, size, size)
    target[0, :, size // 2 :, 4:-4] = 1
    target[1, :, 4 : size // 3, 8:-8] = 1
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-3)
    criterion = BceDiceLoss()
    for _ in range(steps):
        loss = criterion(model(images), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # Batch statistics: BN running averages of a 2-image batch lag behind (2x2 bottleneck).
    with torch.no_grad():
        pred = model(images).sigmoid() > 0.5
    inter = (pred & (target > 0)).sum().item()
    union = (pred | (target > 0)).sum().item()
    assert inter / union > 0.9
