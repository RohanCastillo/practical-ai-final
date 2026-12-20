"""Train the CNN with early stopping on validation loss."""

import copy

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from pcam_robustness.model import TumorCNN

# With lr_schedule "plateau": halve the learning rate after this many epochs
# without a better validation loss (early stopping waits longer).
LR_DROP_FACTOR = 0.5
LR_DROP_PATIENCE_EPOCHS = 2


def select_device() -> torch.device:
    """Use a GPU when one is available (Amarel), otherwise the CPU.

    Returns:
        The device to train on.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def random_orientation(images: torch.Tensor) -> torch.Tensor:
    """Give each patch a random one of its 8 orientations.

    The 8 are 4 rotations by 90 degrees, each with or without a mirror flip.
    Tissue has no natural "up", so the label does not change.

    Args:
        images: Batch of patches, shape (patches, 3, 96, 96).

    Returns:
        The reoriented patches, same shape.
    """
    patch_count = len(images)
    flipped = torch.rand(patch_count) < 0.5
    images = torch.where(flipped[:, None, None, None], images.flip(-1), images)
    rotations = torch.stack([images.rot90(turns, dims=(2, 3)) for turns in range(4)])
    turns = torch.randint(0, 4, (patch_count,))
    return rotations[turns, torch.arange(patch_count)]


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Run one pass over a loader, training only if an optimizer is given.

    Training passes give each patch a random orientation first.

    Args:
        model: The model.
        loader: Batches of (images, labels).
        device: Where to run the model.
        optimizer: Updates the weights; None to only measure the loss.

    Returns:
        Mean binary cross-entropy loss per patch.
    """
    model.train(optimizer is not None)
    loss_function = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            if optimizer is not None:
                images = random_orientation(images)
            loss = loss_function(model(images.to(device)), labels.to(device))
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
    return total_loss / len(loader.dataset)  # type: ignore[arg-type]


def train_cnn(
    train_data: Dataset, valid_data: Dataset, config: dict, device: torch.device
) -> tuple[TumorCNN, list[dict]]:
    """Train the CNN and keep the weights from its best validation epoch.

    Stops when validation loss has not improved for config["patience"] epochs.
    AdamW with config["weight_decay"] (0 is plain Adam); with
    config["lr_schedule"] == "plateau" the learning rate drops when validation
    loss stalls.

    Args:
        train_data: Training patches.
        valid_data: Validation patches.
        config: Settings from configs/cnn.yaml.
        device: Where to train.

    Returns:
        The trained model and, per epoch, the loss on each split and the
        learning rate used.
    """
    torch.manual_seed(config["seed"])
    model = TumorCNN(config["conv_channels"], config["dropout"]).to(device)
    train_loader = DataLoader(
        train_data,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(config["seed"]),
        num_workers=config["num_workers"],
    )
    valid_loader = DataLoader(
        valid_data, batch_size=config["batch_size"], num_workers=config["num_workers"]
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=LR_DROP_FACTOR, patience=LR_DROP_PATIENCE_EPOCHS
        )
        if config["lr_schedule"] == "plateau"
        else None
    )
    history: list[dict] = []
    best_state, best_loss, best_epoch = None, float("inf"), 0
    for epoch in range(1, config["max_epochs"] + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss = run_epoch(model, train_loader, device, optimizer)
        valid_loss = run_epoch(model, valid_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "learning_rate": learning_rate,
            }
        )
        if scheduler is not None:
            scheduler.step(valid_loss)
        if valid_loss < best_loss:
            best_loss, best_epoch = valid_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config["patience"]:
            break
    model.load_state_dict(best_state)  # type: ignore[arg-type]
    return model, history
