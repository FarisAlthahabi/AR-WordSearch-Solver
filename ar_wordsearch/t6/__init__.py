"""T6 (optional): four OpenCV building blocks rebuilt from scratch with NumPy only.

    homography  - DLT with coordinate normalisation, and RANSAC
    warp        - inverse warping with bilinear interpolation
    ncc         - normalized cross-correlation template matching
    morphology  - erosion, dilation, opening, closing
    components  - connected components labeling

None of these modules calls OpenCV. `scripts/compare_t6.py` and `tests/test_t6.py`
compare them with OpenCV on the project images.
"""
from .components import connected_components
from .homography import apply_homography, dlt, ransac_homography
from .morphology import closing, dilate, erode, opening, structuring_element
from .ncc import match_template_ncc, match_template_ssd, ncc_patches
from .warp import bilinear_sample, warp_perspective
