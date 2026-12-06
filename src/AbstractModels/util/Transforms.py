from PIL import Image

import numpy as np

import torch

import math
from torch import Tensor
from typing import List, Tuple, Optional, Dict
from torchvision.transforms import functional as F, InterpolationMode
from torchvision.transforms.transforms import RandomErasing

class Cutout(object):
    """Randomly mask out one or more patches from an image.

    Args:
        n_holes (int): Number of patches to cut out of each image.
        length (int): The length (in pixels) of each square patch.
    """
    def __init__(self, n_holes, length, prob=1.0):
        self.n_holes = n_holes
        self.length = length
        self.prob = prob

    def __call__(self, img: Image.Image | torch.Tensor) -> Image.Image:
        """
        Args:
            img (PIL Image): PIL Image of size (H, W, C).
        Returns:
            PIL Image: Image with n_holes of dimension length x length cut out of it.
        """
        if np.random.rand() >= self.prob and self.prob < 1.0:
            return img
    
        torch_flag = False
        if isinstance(img, torch.Tensor):
            img = img.permute(1, 2, 0).numpy()
            torch_flag = True

        img = np.array(img)
        h, w, _ = img.shape

        mask = np.ones((h, w), np.float32)

        for _ in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[y1: y2, x1: x2] = 0.

        mask = np.expand_dims(mask, axis=-1)
        img = img * mask

        if torch_flag:
            img = torch.as_tensor(img).permute(2, 0, 1)
        else:
            img = Image.fromarray(img.astype(np.uint8))

        return img
    
def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    '''
    Code adapted from https://github.com/facebookresearch/mixup-cifar10/blob/main/train.py
    
    Returns mixed inputs, pairs of targets, and lambda
    
    
    Args:
        x: input batch
        y: target batch
        is_snn: whether the model is an SNN
        alpha: parameter for beta distribution

    Returns:
        mixed_x: mixed input batch
        y_a: target batch
        y_b: target batch
        lam: lambda
    '''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    if len(x.size()) == 5: # Temporal Data
        batch_size = x.size()[1]
    else: # Spatial Data
        batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    if len(x.size()) == 5: # Temporal Data
        mixed_x = lam * x + (1 - lam) * x[:, index, :, :, :]
    else: # Spatial Data
        mixed_x = lam * x + (1 - lam) * x[index, :]
        
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam

def rand_bbox(size: int, lam: float) -> tuple[int, int, int, int]:
    """
    Code adapted from https://github.com/Intelligent-Computing-Lab-Yale/NDA_SNN/blob/main/functions/data_loaders.py
    
    Returns a random square bbox based on lambda
    
    Args:
        size: size of the image
        lam: lambda
        
    Returns:
        bbx1: x1 coordinate
        bby1: y1 coordinate
        bbx2: x2 coordinate
        bby2: y2 coordinate
    """
    W = size[-1]
    H = size[-2]
    cut_rat = np.sqrt(1. - lam)
    cut_w = np.int32(W * cut_rat)
    cut_h = np.int32(H * cut_rat)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2


def cutmix(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Code adapted from https://github.com/Intelligent-Computing-Lab-Yale/NDA_SNN/blob/main/functions/data_loaders.py
    
    Returns mixed inputs, pairs of targets, and lambda
    
    Args:
        x: input batch
            - Shape: (T, B, C, H, W) or (B, C, H, W)
        y: target batch
        alpha: parameter for beta distribution
        
    Returns:
        input: mixed input batch
        target_a: target batch
        target_b: target batch
        lam: lambda
    """
    lam = np.random.beta(alpha, alpha)
    if x.ndim == 5: # Temporal Data
        rand_index = torch.randperm(x.size()[1]).to(x.device)
    elif x.ndim == 4: # Spatial Data
        rand_index = torch.randperm(x.size()[0]).to(x.device)

    target_a = y
    target_b = y[rand_index]

    # generate mixed sample
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    if x.ndim == 5: # Temporal Data
        x[:, :, :, bbx1:bbx2, bby1:bby2] = x[:, rand_index, :, bbx1:bbx2, bby1:bby2]
    elif x.ndim == 4: # Spatial Data
        x[:, :, bbx1:bbx2, bby1:bby2] = x[rand_index, :, bbx1:bbx2, bby1:bby2]
    # adjust lambda to exactly match pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    return x, target_a, target_b, lam

class SNNAugmentWide(torch.nn.Module):
    r"""Dataset-independent data-augmentation with TrivialAugment Wide, as described in
    `"TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation" <https://arxiv.org/abs/2103.10158>`.
    If the image is torch Tensor, it should be of type torch.uint8, and it is expected
    to have [..., 1 or 3, H, W] shape, where ... means an arbitrary number of leading dimensions.
    If img is PIL Image, it is expected to be in mode "L" or "RGB".

    Args:
        num_magnitude_bins (int): The number of different magnitude values.
        interpolation (InterpolationMode): Desired interpolation enum defined by
            :class:`torchvision.transforms.InterpolationMode`. Default is ``InterpolationMode.NEAREST``.
            If input is Tensor, only ``InterpolationMode.NEAREST``, ``InterpolationMode.BILINEAR`` are supported.
        fill (sequence or number, optional): Pixel fill value for the area outside the transformed
            image. If given a number, the value is used for all bands respectively.
        """

    def __init__(self, num_magnitude_bins: int = 31, interpolation: InterpolationMode = InterpolationMode.NEAREST,
                 fill: Optional[List[float]] = None) -> None:
        super().__init__()
        self.num_magnitude_bins = num_magnitude_bins
        self.interpolation = interpolation
        self.fill = fill
        self.cutout = RandomErasing(p=1, scale=(0.001, 0.11), ratio=(1, 1))


    def _augmentation_space(self, num_bins: int) -> Dict[str, Tuple[Tensor, bool]]:
        return {
            # op_name: (magnitudes, signed)
            "Identity": (torch.tensor(0.0), False),
            "ShearX": (torch.linspace(-0.3, 0.3, num_bins), True),
            "TranslateX": (torch.linspace(-5.0, 5.0, num_bins), True),
            "TranslateY": (torch.linspace(-5.0, 5.0, num_bins), True),
            "Rotate": (torch.linspace(-30.0, 30.0, num_bins), True),
            "Cutout": (torch.linspace(1.0, 30.0, num_bins), True)
        }

    def forward(self, img: Tensor) -> Tensor:
        """
            img (PIL Image or Tensor): Image to be transformed.

        Returns:
            PIL Image or Tensor: Transformed image.
        """
        fill = self.fill
        if isinstance(img, Tensor):
            if isinstance(fill, (int, float)):
                fill = [float(fill)] * F.get_image_num_channels(img)
            elif fill is not None:
                fill = [float(f) for f in fill]

        op_meta = self._augmentation_space(self.num_magnitude_bins)
        op_index = int(torch.randint(len(op_meta), (1,)).item())
        op_name = list(op_meta.keys())[op_index]
        magnitudes, signed = op_meta[op_name]
        magnitude = float(magnitudes[torch.randint(len(magnitudes), (1,), dtype=torch.long)].item()) \
            if magnitudes.ndim > 0 else 0.0
        if signed and torch.randint(2, (1,)):
            magnitude *= -1.0
        if op_name == "Cutout":
            return self.cutout(img)
        else:
            return _apply_op(img, op_name, magnitude, interpolation=self.interpolation, fill=fill)

    def __repr__(self) -> str:
        s = self.__class__.__name__ + '('
        s += 'num_magnitude_bins={num_magnitude_bins}'
        s += ', interpolation={interpolation}'
        s += ', fill={fill}'
        s += ')'
        return s.format(**self.__dict__)

def _apply_op(img: Tensor, op_name: str, magnitude: float,
              interpolation: InterpolationMode, fill: Optional[List[float]]):
    if op_name == "ShearX":
        img = F.affine(img, angle=0.0, translate=[0, 0], scale=1.0, shear=[math.degrees(magnitude), 0.0],
                       interpolation=interpolation, fill=fill)
    elif op_name == "ShearY":
        img = F.affine(img, angle=0.0, translate=[0, 0], scale=1.0, shear=[0.0, math.degrees(magnitude)],
                       interpolation=interpolation, fill=fill)
    elif op_name == "TranslateX":
        img = F.affine(img, angle=0.0, translate=[int(magnitude), 0], scale=1.0,
                       interpolation=interpolation, shear=[0.0, 0.0], fill=fill)
    elif op_name == "TranslateY":
        img = F.affine(img, angle=0.0, translate=[0, int(magnitude)], scale=1.0,
                       interpolation=interpolation, shear=[0.0, 0.0], fill=fill)
    elif op_name == "Rotate":
        img = F.rotate(img, magnitude, interpolation=interpolation, fill=fill)
    elif op_name == "Brightness":
        img = F.adjust_brightness(img, 1.0 + magnitude)
    elif op_name == "Color":
        img = F.adjust_saturation(img, 1.0 + magnitude)
    elif op_name == "Contrast":
        img = F.adjust_contrast(img, 1.0 + magnitude)
    elif op_name == "Sharpness":
        img = F.adjust_sharpness(img, 1.0 + magnitude)
    elif op_name == "Posterize":
        img = F.posterize(img, int(magnitude))
    elif op_name == "Solarize":
        img = F.solarize(img, magnitude)
    elif op_name == "AutoContrast":
        img = F.autocontrast(img)
    elif op_name == "Equalize":
        img = F.equalize(img)
    elif op_name == "Invert":
        img = F.invert(img)

    elif op_name == "Identity":
        pass
    else:
        raise ValueError("The provided operator {} is not recognized.".format(op_name))
    return img