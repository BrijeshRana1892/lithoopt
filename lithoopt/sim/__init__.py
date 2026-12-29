"""Step 1: NumPy reference simulator. This is the ground truth for later steps."""

from .abbe import aerial_image
from .mask import contact_array, from_png, l_shape, lines_spaces
from .metrics import contrast, printed_widths
from .pupil import DEFAULT_OPTICS, Optics
from .resist import DEFAULT_THRESHOLD, printed
from .source import annular, conventional

__all__ = [
    "aerial_image", "lines_spaces", "contact_array", "l_shape", "from_png",
    "contrast", "printed_widths", "Optics", "DEFAULT_OPTICS", "printed",
    "DEFAULT_THRESHOLD", "conventional", "annular",
]
