from pathlib import Path
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import HeterophilousGraphDataset, Planetoid


HETEROPHILY_DATASETS = (
    "Roman-Empire",
    "Amazon-Ratings",
    "Minesweeper",
    "Tolokers",
    "Questions",
)

EXPECTED_DATASET_SHAPES = {
    "Roman-Empire": (22662, 300, 18),
    "Amazon-Ratings": (24492, 300, 5),
    "Minesweeper": (10000, 7, 2),
    "Tolokers": (11758, 10, 2),
    "Questions": (48921, 301, 2),
}


def select_split_mask(mask: torch.Tensor, split_id: int, split_name: str) -> torch.Tensor:
    if mask.ndim == 1:
        if split_id != 0:
            raise ValueError(f"Dataset mask '{split_name}' is 1-D; split_id must be 0.")
        selected = mask
    elif mask.ndim == 2:
        if split_id < 0 or split_id >= mask.shape[1]:
            raise ValueError(
                f"split_id={split_id} out of range for '{split_name}' "
                f"with {mask.shape[1]} splits"
            )
        selected = mask[:, split_id]
    else:
        raise ValueError(f"Unexpected mask shape {tuple(mask.shape)} for '{split_name}'")
    if selected.dtype != torch.bool:
        raise TypeError(f"Mask '{split_name}' must be boolean, got {selected.dtype}")
    return selected


def load_dataset(
    name: str,
    root: str | Path,
    split_id: int = 0,
) -> tuple[Data, dict[str, torch.Tensor], int]:
    root = Path(root)
    if name in HETEROPHILY_DATASETS:
        dataset = HeterophilousGraphDataset(root=str(root / "heterophilous"), name=name)
    elif name == "Cora":
        dataset = Planetoid(root=str(root / "planetoid"), name="Cora")
    else:
        raise ValueError(f"Unknown dataset '{name}'. Available: {', '.join((*HETEROPHILY_DATASETS, 'Cora'))}")

    data = dataset[0]
    for required in ("x", "edge_index", "y"):
        if not hasattr(data, required):
            raise ValueError(f"Dataset '{name}' is missing '{required}'")
    validate_data(data, name)

    if not hasattr(data, "train_mask"):
        raise ValueError(f"Dataset '{name}' does not provide train_mask")
    if not hasattr(data, "val_mask"):
        raise ValueError(f"Dataset '{name}' does not provide validation mask")
    if not hasattr(data, "test_mask"):
        raise ValueError(f"Dataset '{name}' does not provide test_mask")

    masks = {
        "train": select_split_mask(data.train_mask, split_id, "train_mask"),
        "val": select_split_mask(data.val_mask, split_id, "val_mask"),
        "test": select_split_mask(data.test_mask, split_id, "test_mask"),
    }
    validate_masks(data, masks)

    split_counts = {
        mask.shape[1] if mask.ndim == 2 else 1
        for mask in (data.train_mask, data.val_mask, data.test_mask)
    }
    if len(split_counts) != 1:
        raise ValueError(f"Train/validation/test masks have different split counts: {split_counts}")
    num_splits = split_counts.pop()
    data.train_mask = masks["train"]
    data.val_mask = masks["val"]
    data.test_mask = masks["test"]
    return data, masks, num_splits


def validate_data(data: Data, name: str) -> None:
    if data.x.ndim != 2 or data.y.ndim != 1:
        raise ValueError(f"Expected x=[nodes, features] and y=[nodes] for '{name}'")
    if data.x.shape[0] != data.y.shape[0] or data.x.shape[0] != data.num_nodes:
        raise ValueError(f"Inconsistent node counts in x, y, and edge_index for '{name}'")
    if not torch.isfinite(data.x).all():
        raise ValueError(f"Dataset '{name}' contains non-finite node features")
    if data.y.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"Dataset '{name}' labels must have an integer dtype")
    if data.y.numel() == 0 or int(data.y.min()) < 0:
        raise ValueError(f"Dataset '{name}' labels must be non-empty and non-negative")
    if data.edge_index.ndim != 2 or data.edge_index.shape[0] != 2:
        raise ValueError(f"Dataset '{name}' edge_index must have shape [2, edges]")
    if data.edge_index.numel():
        if int(data.edge_index.min()) < 0 or int(data.edge_index.max()) >= data.num_nodes:
            raise ValueError(f"Dataset '{name}' edge_index contains an invalid node index")

    expected = EXPECTED_DATASET_SHAPES.get(name)
    actual = (int(data.num_nodes), int(data.num_node_features), int(data.y.max()) + 1)
    if expected is not None and actual != expected:
        raise ValueError(f"Unexpected dimensions for '{name}': expected {expected}, got {actual}")


def validate_masks(data: Data, masks: dict[str, torch.Tensor]) -> None:
    num_nodes = data.num_nodes
    for name, mask in masks.items():
        if tuple(mask.shape) != (num_nodes,):
            raise ValueError(f"{name} mask shape {tuple(mask.shape)} != ({num_nodes},)")
    train = masks["train"]
    val = masks["val"]
    test = masks["test"]
    if bool((train & val).any()) or bool((train & test).any()) or bool((val & test).any()):
        raise ValueError("Train/validation/test masks overlap")
    if not train.any() or not val.any() or not test.any():
        raise ValueError("One or more selected masks are empty")
    if data.edge_index.numel():
        if int(data.edge_index.min()) < 0 or int(data.edge_index.max()) >= num_nodes:
            raise ValueError("edge_index contains an invalid node index")
