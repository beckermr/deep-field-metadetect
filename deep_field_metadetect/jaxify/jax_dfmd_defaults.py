from ngmix.moments import MOMENTS_NAME_MAP

from deep_field_metadetect.jaxify.jax_utils import (
    compute_dk,
    compute_kim_size,
    compute_max_objects,
)

DEFAULT_NXY_PSF = 53
DEFAULT_PIXEL_SCALE = 0.2
DEFAULT_PSF_FFT_SIZE = 64
DEFAULT_IMAGE_FFT_SIZE = 256
DEAFAULT_COADD_SIZE = 201
DEFAULT_NUMBER_DENSITY = 50.0  # objects per square arcminute
DEFAULT_MOMENT_STAMP_SIZE = 48

DEFAULT_RECONV_DK = compute_dk(
    pixel_scale=DEFAULT_PIXEL_SCALE, image_size=DEFAULT_NXY_PSF
)
DEFAULT_KIM_SIZE = compute_kim_size(image_size=DEFAULT_NXY_PSF)

MAX_OBJECTS = compute_max_objects(
    field_size=DEAFAULT_COADD_SIZE,
    pixel_scale=DEFAULT_PIXEL_SCALE,
    number_density=DEFAULT_NUMBER_DENSITY,
)

# same bit values as ngmix.flags
NONPOS_FLUX = 2**2
NONPOS_VAR = 2**6

EDGE_HIT = 2**20
PSF_FAILURE = 2**21
NOMOMENTS_FAILURE = 2**23
ZERO_WEIGHTS = 2**25
MISSING_BAND = 2**27
INCONSISTENT_BANDS = 2**28


MF_IND = MOMENTS_NAME_MAP["MF"]
