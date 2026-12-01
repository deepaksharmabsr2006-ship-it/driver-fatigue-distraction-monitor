import os
import csv
import glob
from typing import List, Tuple, Dict

# Simple dataset loader interfaces for the driver fatigue monitoring project.
# The loaders are deliberately lightweight and rely on the directory layout created
# during the data download phase.

class KaggleDMSLoader:
    """Loader for Kaggle Driver Monitoring System (DMS) style datasets.

    Expected layout under ``root_path``::

        root_path/
            images/          # image files (jpg/png)
            labels/          # per‑image label files, each a txt with space‑separated label ids

    Each label file has one line per label (e.g. "Phone", "ClosedEye").
    The loader returns a list of ``(image_path, label_list)`` tuples.
    """

    def __init__(self, root_path: str, split: str = "train"):
        self.root_path = os.path.abspath(root_path)
        self.split = split
        self.images_dir = os.path.join(self.root_path, "images")
        self.labels_dir = os.path.join(self.root_path, "labels")
        if not os.path.isdir(self.images_dir) or not os.path.isdir(self.labels_dir):
            raise FileNotFoundError(f"Kaggle DMS dataset missing expected subfolders in {self.root_path}")

    def _load_labels(self) -> Dict[str, List[str]]:
        label_map: Dict[str, List[str]] = {}
        label_files = glob.glob(os.path.join(self.labels_dir, "*.txt"))
        for lf in label_files:
            base = os.path.splitext(os.path.basename(lf))[0]
            with open(lf, "r", encoding="utf-8") as f:
                # one label per line, strip whitespace, ignore empties
                labels = [ln.strip() for ln in f if ln.strip()]
            label_map[base] = labels
        return label_map

    def __iter__(self):
        label_map = self._load_labels()
        image_paths = glob.glob(os.path.join(self.images_dir, "*.*"))
        for img_path in image_paths:
            base = os.path.splitext(os.path.basename(img_path))[0]
            labels = label_map.get(base, [])
            yield (img_path, labels)

    def __len__(self):
        return len(glob.glob(os.path.join(self.images_dir, "*.*")))


class Tyty28DMDDataset:
    """Loader for the ``tyty28`` Driver‑Inattention DMD dataset.

    Expected layout::

        root_path/
            images/                # image files
            _annotations.txt       # tab‑separated: ``image_name class_id``
            _classes.txt           # one class name per line, line index = class_id

    The loader returns ``(image_path, class_id)`` tuples.
    """

    def __init__(self, root_path: str, split: str = "train"):
        self.root_path = os.path.abspath(root_path)
        self.images_dir = os.path.join(self.root_path, "images")
        self.annotations_path = os.path.join(self.root_path, "_annotations.txt")
        self.classes_path = os.path.join(self.root_path, "_classes.txt")
        if not os.path.isdir(self.images_dir):
            raise FileNotFoundError(f"Images folder missing in {self.root_path}")
        if not os.path.isfile(self.annotations_path) or not os.path.isfile(self.classes_path):
            raise FileNotFoundError("_annotations.txt or _classes.txt not found in dataset root")
        self._load_mappings()

    def _load_mappings(self):
        # class_id -> class_name
        with open(self.classes_path, "r", encoding="utf-8") as f:
            self.classes = [ln.strip() for ln in f if ln.strip()]
        # image_name -> class_id (int)
        self.annotations: Dict[str, int] = {}
        with open(self.annotations_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()  # e.g. "img_001.jpg 2"
                if len(parts) != 2:
                    continue
                img_name, class_id_str = parts
                self.annotations[img_name] = int(class_id_str)

    def __iter__(self):
        for img_name, class_id in self.annotations.items():
            img_path = os.path.join(self.images_dir, img_name)
            if os.path.isfile(img_path):
                yield (img_path, class_id)

    def __len__(self):
        return len(self.annotations)


def get_loader(name: str, root_path: str, split: str = "train"):
    """Factory returning a loader instance.

    ``name`` can be ``"kaggle_dms"`` or ``"tyty28_dmd"`` (case‑insensitive).
    """
    name = name.lower()
    if name == "kaggle_dms":
        return KaggleDMSLoader(root_path, split)
    if name == "tyty28_dmd":
        return Tyty28DMDDataset(root_path, split)
    raise ValueError(f"Unknown dataset name: {name}")
