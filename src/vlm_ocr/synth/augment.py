"""Image augmentation placeholders."""


def rotate_image(image, degrees: int):
    """Rotate by 90, 180, or 270 degrees (TODO: implement and verify)."""
    if degrees not in {90, 180, 270}:
        raise ValueError("degrees must be 90, 180, or 270")
    raise NotImplementedError


def blur_image(image):
    """Return a blurred copy of an image (TODO)."""
    raise NotImplementedError


def blank_image(image):
    """Return a blank image with matching dimensions (TODO)."""
    raise NotImplementedError


def negative_image(image):
    """Return a color-negative image (TODO)."""
    raise NotImplementedError
