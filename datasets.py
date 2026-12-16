from __future__ import annotations
from pathlib import Path
import numpy as np

CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
)
CORRUPTION_FAMILIES = {
    **{c: "noise" for c in ("gaussian_noise", "shot_noise", "impulse_noise")},
    **{c: "blur" for c in ("defocus_blur", "glass_blur", "motion_blur", "zoom_blur")},
    **{c: "weather" for c in ("snow", "frost", "fog", "brightness")},
    **{c: "digital" for c in ("contrast", "elastic_transform", "pixelate", "jpeg_compression")},
}
CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
)
CIFAR100_CLASSES = (
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
)


def class_names_for(dataset: str):
    if dataset == "cifar10":
        return list(CIFAR10_CLASSES)
    if dataset == "cifar100":
        return list(CIFAR100_CLASSES)
    raise ValueError(f"Unsupported dataset {dataset!r}")


def find_c_root(root: str | Path):
    """Find labels.npy at either root or root/CIFAR-10-C / root/CIFAR-100-C."""
    path = Path(root).expanduser()
    if (path / "labels.npy").exists():
        return path
    for candidate in ("CIFAR-10-C", "CIFAR-100-C"):
        if (path / candidate / "labels.npy").exists():
            return path / candidate
    raise FileNotFoundError(f"No labels.npy found beneath {path}. Extract an official CIFAR-C .tar archive first.")


def load_cifar_c_labels(root: str | Path) -> np.ndarray:
    root = find_c_root(root)
    arr = np.load(root / "labels.npy", mmap_mode="r")
    if len(arr) not in (10000, 50000):
        raise ValueError(f"Unexpected labels.npy length {len(arr)}. Expected 10000 or 50000.")
    labels = np.array(arr[:10000], dtype=np.int64)
    if len(arr) == 50000:
        for k in range(1, 5):
            if not np.array_equal(labels, np.asarray(arr[k*10000:(k+1)*10000])):
                raise ValueError("labels.npy did not repeat labels across severity blocks")
    return labels


def open_corruption(root: str | Path, corruption: str):
    if corruption not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption: {corruption}")
    path = find_c_root(root) / f"{corruption}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")
    arr = np.load(path, mmap_mode="r")
    if arr.shape != (50000, 32, 32, 3):
        raise ValueError(f"Unexpected shape for {path.name}: {arr.shape}")
    return arr


def stratified_indices(labels: np.ndarray, size: int, seed: int = 42) -> np.ndarray:
    if size <= 0 or size > len(labels):
        raise ValueError(f"size must be in [1, {len(labels)}]")
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    base, extra = divmod(size, len(classes))
    random_classes = rng.permutation(classes)
    wanted = {int(c): base + (i < extra) for i, c in enumerate(random_classes)}
    selected = []
    for c in classes:
        choices = np.flatnonzero(labels == c)
        n = wanted[int(c)]
        if n > len(choices):
            raise ValueError(f"Requested {n} images of class {c}; only {len(choices)} available")
        selected.extend(rng.choice(choices, size=n, replace=False).tolist())
    return np.sort(np.asarray(selected, dtype=np.int32))
