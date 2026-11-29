"""Combine per-band Gaussian weighted moments across bands.

All functions take per-band quantities stacked along a leading band axis.
"""

import jax.numpy as jnp

from deep_field_metadetect.jaxify.jax_dfmd_defaults import ZERO_WEIGHTS


def get_band_weight(weight):
    """Per-band averaging weight: median of the positive inverse-variance pixels.

    Matches ``res["wgt"]`` in ``metadetect.fitting._fit_obs``.

    Parameters
    ----------
    weight : jnp.ndarray
        The weight (inverse variance) map of the stamp.

    Returns
    -------
    wgt : jnp.ndarray
        The median of ``weight[weight > 0]``, or 0 if no pixel has positive weight.
    flags : jnp.ndarray
        ``ZERO_WEIGHTS`` if no pixel has positive weight, else 0.
    """
    med = jnp.nanmedian(jnp.where(weight > 0, weight, jnp.nan))
    wgt = jnp.where(jnp.isnan(med), 0.0, med)
    flags = jnp.where(wgt > 0, 0, ZERO_WEIGHTS).astype(jnp.int32)
    return wgt, flags
