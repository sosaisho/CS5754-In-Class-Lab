import numpy as np
from .autograd import Tensor

from typing import Iterator, Optional, List, Sized, Union, Iterable, Any


class Transform:
    def __call__(self, x):
        raise NotImplementedError


class RandomFlipHorizontal(Transform):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        """
        Horizonally flip an image, specified as n H x W x C NDArray.
        Args:
            img: H x W x C NDArray of an image
        Returns:
            H x W x C ndarray corresponding to image flipped with probability self.p
        Note: use the provided code to provide randomness, for easier testing
        """
        flip_img = np.random.rand() < self.p
        ### BEGIN SOLUTION
        return np.flip(img, axis=1) if flip_img else img
        ### END SOLUTION


class RandomCrop(Transform):
    def __init__(self, padding=3):
        self.padding = padding

    def __call__(self, img):
        """Zero pad and then randomly crop an image.
        Args:
             img: H x W x C NDArray of an image
        Return
            H x W x C NAArray of cliped image
        Note: generate the image shifted by shift_x, shift_y specified below
        """
        shift_x, shift_y = np.random.randint(
            low=-self.padding, high=self.padding + 1, size=2
        )
        ### BEGIN SOLUTION
        img0 = np.pad(
            img, ((self.padding, self.padding), (self.padding, self.padding), (0, 0))
        )
        i, j = shift_x + self.padding, shift_y + self.padding
        return img0[i : i + img.shape[0], j : j + img.shape[1], :]
        ### END SOLUTION


class Dataset:
    r"""An abstract class representing a `Dataset`.

    All subclasses should overwrite :meth:`__getitem__`, supporting fetching a
    data sample for a given key. Subclasses must also overwrite
    :meth:`__len__`, which is expected to return the size of the dataset.
    """

    def __init__(self, transforms: Optional[List] = None):
        self.transforms = transforms

    def __getitem__(self, index) -> object:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def apply_transforms(self, x):
        if self.transforms is not None:
            # apply the transforms
            for tform in self.transforms:
                x = tform(x)
        return x


class DataLoader:
    r"""
    Data loader. Combines a dataset and a sampler, and provides an iterable over
    the given dataset.
    Args:
        dataset (Dataset): dataset from which to load the data.
        batch_size (int, optional): how many samples per batch to load
            (default: ``1``).
        shuffle (bool, optional): set to ``True`` to have the data reshuffled
            at every epoch (default: ``False``).
    """
    dataset: Dataset
    batch_size: Optional[int]

    def __init__(
        self,
        dataset: Dataset,
        batch_size: Optional[int] = 1,
        shuffle: bool = False,
    ):

        self.dataset = dataset
        self.shuffle = shuffle
        self.batch_size = batch_size
        if not self.shuffle:
            self.ordering = np.array_split(
                np.arange(len(dataset)), range(batch_size, len(dataset), batch_size)
            )

    def __iter__(self):
        ### BEGIN SOLUTION
        if self.shuffle:
            r = range(self.batch_size, len(self.dataset), self.batch_size)
            self.ordering = np.array_split(np.random.permutation(len(self.dataset)), r)
        self.batch_index = 0
        ### END SOLUTION
        return self

    def __next__(self):
        ### BEGIN SOLUTION
        if self.batch_index >= len(self.ordering):
            raise StopIteration
        data = [self.dataset[i] for i in self.ordering[self.batch_index]]
        self.batch_index += 1

        batches = [np.stack([d[i] for d in data]) for i in range(len(data[0]))]
        return tuple([Tensor(b) for b in batches])
        ### END SOLUTION


class MNISTDataset(Dataset):
    def __init__(
        self,
        image_filename: str,
        label_filename: str,
        transforms: Optional[List] = None,
    ):
        ### BEGIN SOLUTION
        super().__init__(transforms)

        import gzip
        import struct

        with gzip.open(image_filename, "rb") as f:
            magic, size, sx, sy = struct.unpack(">iiii", f.read(16))
            X = np.frombuffer(f.read(size * sy * sy), dtype=np.uint8)
            self.X = (X.astype(np.float32) / 255).reshape(size, sy, sx, 1)

        with gzip.open(label_filename, "rb") as f:
            magic, size = struct.unpack(">ii", f.read(8))
            self.y = np.frombuffer(f.read(size), dtype=np.uint8)
        ### END SOLUTION

    def __getitem__(self, index) -> object:
        ### BEGIN SOLUTION
        return self.apply_transforms(self.X[index]), self.y[index]
        ### END SOLUTION

    def __len__(self) -> int:
        ### BEGIN SOLUTION
        return len(self.y)
        ### END SOLUTION


class NDArrayDataset(Dataset):
    def __init__(self, *arrays):
        self.arrays = arrays

    def __len__(self) -> int:
        return self.arrays[0].shape[0]

    def __getitem__(self, i) -> object:
        return tuple([a[i] for a in self.arrays])
