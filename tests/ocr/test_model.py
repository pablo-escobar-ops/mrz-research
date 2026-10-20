import pytest

torch = pytest.importorskip("torch")

from mrz.ocr.codec import CtcCodec  # noqa: E402
from mrz.ocr.model import (  # noqa: E402
    OPENOCR_EN_SYMBOLS,
    MrzRecognizer,
    OcrModelConfig,
    build_model,
    load_pretrained,
)

pytestmark = pytest.mark.slow


def test_forward_shape_and_size() -> None:
    model = build_model(OcrModelConfig(variant="tiny")).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 48, 1024))
    assert out.shape == (2, 256, 38)
    n_params = sum(p.numel() for p in model.parameters())
    assert 4.9e6 < n_params < 5.3e6  # OpenOCR reports 5.13M for SVTRv2-T (95 classes)


def test_load_pretrained_maps_classifier_rows(tmp_path) -> None:  # type: ignore[no-untyped-def]
    source = MrzRecognizer(OcrModelConfig(), num_classes=len(OPENOCR_EN_SYMBOLS) + 1)
    state = {}
    for key, value in source.state_dict().items():
        new_key = (
            key
            if key.startswith("encoder.")
            else key.replace("decoder.", "decoder.ctc_decoder.", 1)
        )
        state[new_key] = value
    state["decoder.gtc_decoder.unused"] = torch.zeros(3)  # other heads are ignored
    path = tmp_path / "best.pth"
    torch.save({"state_dict": state}, path)

    model = build_model(OcrModelConfig())
    load_pretrained(model, path)
    codec = CtcCodec()
    w_src, w_dst = source.decoder.fc.weight, model.decoder.fc.weight
    assert torch.equal(w_dst[0], w_src[0])  # blank
    for ch in "0A<Z":
        assert torch.equal(w_dst[codec.encode(ch)[0]], w_src[OPENOCR_EN_SYMBOLS.index(ch) + 1])
    assert torch.equal(
        model.encoder.pope.patch_embed[0].conv.weight,
        source.encoder.pope.patch_embed[0].conv.weight,
    )


def test_overfits_one_batch() -> None:
    torch.manual_seed(0)
    codec = CtcCodec()
    model = build_model(OcrModelConfig(drop_path_rate=0.0))
    images = torch.randn(2, 3, 48, 128)
    texts = ["P<UTO", "L8989"]
    targets = torch.tensor([i for t in texts for i in codec.encode(t)])
    lengths = torch.tensor([len(t) for t in texts])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    ctc = torch.nn.CTCLoss(zero_infinity=True)
    for _ in range(200):  # CTC needs ~120 steps to leave the all-blank plateau
        log_probs = model(images).log_softmax(-1).permute(1, 0, 2)
        loss = ctc(log_probs, targets, torch.full((2,), log_probs.shape[0]), lengths)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        decoded = codec.decode(model(images).softmax(-1).numpy())
    assert [d.text for d in decoded] == texts
