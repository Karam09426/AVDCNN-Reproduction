import torch

from avdcnn.model import ADCNN, AVDCNN


def test_avdcnn_forward_shapes():
    model = AVDCNN()
    model.eval()
    audio = torch.randn(4, 1, 257, 5)
    visual = torch.randn(4, 3, 80, 24)
    with torch.no_grad():
        outputs = model(audio, visual)
    assert outputs["audio"].shape == (4, 257)
    assert outputs["visual"].shape == (4, 1152)


def test_adcnn_forward_shape():
    model = ADCNN()
    model.eval()
    audio = torch.randn(4, 1, 257, 5)
    with torch.no_grad():
        output = model(audio)
    assert output.shape == (4, 257)
