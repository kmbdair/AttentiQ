import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def load_metadata(dataset_root):
    metadata_path = os.path.join(
        dataset_root, "face_extraction_metadata.csv"
    )

    metadata = pd.read_csv(metadata_path)

    metadata["detected"] = (
        metadata["detected"].astype(str).str.upper() == "TRUE"
    )

    metadata = metadata[metadata["detected"]].copy()

    metadata["label"] = metadata["label"].str.lower()
    metadata["split"] = metadata["split"].str.lower()

    label_map = {"real": 0, "fake": 1}
    metadata["target"] = metadata["label"].map(label_map)

    assert metadata["target"].notna().all()

    return metadata


def get_image_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


class AttentiQDataset(Dataset):

    def __init__(self, dataframe, root, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        filename = os.path.basename(
            str(row["crop_path"]).replace("\\", "/")
        )

        image_path = os.path.join(
            self.root,
            row["split"],
            filename
        )

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = int(row["target"])

        return image, label


def create_dataloaders(
    dataset_root,
    batch_size=32,
    num_workers=2
):
    metadata = load_metadata(dataset_root)
    transform = get_image_transform()

    datasets = {
        split: AttentiQDataset(
            dataframe=metadata[metadata["split"] == split],
            root=dataset_root,
            transform=transform
        )
        for split in ["train", "validation", "test"]
    }

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        ),
        "validation": DataLoader(
            datasets["validation"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    }

    return datasets, loaders
