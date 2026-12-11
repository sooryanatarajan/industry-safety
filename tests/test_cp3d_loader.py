import numpy as np
import pytest
import torch

from src import cp3d_loader as cl
from src import skeleton as sk

pytestmark = pytest.mark.skipif(not cl.DATA_DIR.exists(), reason="CP3D not present")


@pytest.fixture(scope="module")
def val():
    return cl.CP3DWindows((5,), train=False)


def test_split_is_subject_disjoint():
    assert not set(cl.TRAIN_SUBJECTS) & set(cl.VAL_SUBJECTS)


def test_shapes_and_normalisation(val):
    x, clean, score = val[0]
    assert x.shape == (3, 30, 15)
    assert clean.shape == (3, 31, 15)
    assert 1 <= float(score) <= 15
    assert torch.allclose(x[:, :, sk.MID_HIP], torch.zeros(3, 30), atol=1e-5)
    assert torch.allclose(x[:, :, sk.NECK].norm(dim=0), torch.ones(30), atol=1e-5)
    assert torch.equal(x, clean[:, :30])  # no jitter outside training


def test_people_stand_upright_in_canonical_frame(val):
    # Head is above the ankles in the large majority of frames.
    f = val.frames.numpy()
    ankles = (f[:, sk.R_ANK, 1] + f[:, sk.L_ANK, 1]) / 2
    assert np.mean(f[:, sk.NOSE, 1] > ankles) > 0.95


def test_training_jitter_has_requested_sigma():
    ds = cl.CP3DWindows((5,), train=True)
    diffs = []
    for i in range(0, 200, 4):
        x, clean, _ = ds[i]
        diffs.append((x - clean[:, :30]).flatten())
    assert float(torch.cat(diffs).std()) == pytest.approx(cl.JITTER_SIGMA, rel=0.05)
