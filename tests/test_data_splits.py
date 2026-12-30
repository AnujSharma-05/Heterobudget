import torch

from heterobudget.data.loader import select_split_mask, validate_masks
from torch_geometric.data import Data


def test_select_1d_and_2d_masks():
    assert torch.equal(select_split_mask(torch.tensor([True, False]), 0, "train"), torch.tensor([True, False]))
    mask = torch.tensor([[True, False], [False, True]])
    assert torch.equal(select_split_mask(mask, 1, "train"), torch.tensor([False, True]))


def test_validate_rejects_overlap():
    data = Data(
        x=torch.ones(3, 2),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
        y=torch.tensor([0, 1, 0]),
    )
    data.num_nodes = 3
    masks = {
        "train": torch.tensor([True, False, False]),
        "val": torch.tensor([True, True, False]),
        "test": torch.tensor([False, False, True]),
    }
    try:
        validate_masks(data, masks)
    except ValueError:
        return
    raise AssertionError("Expected overlapping masks to raise")
