"""
delay_estimate.py
─────────────────
Order-of-magnitude time delay for a two-image lensed quasar, assuming a
singular isothermal sphere (SIS) lens.

For an SIS the images sit at theta_A = theta_E + beta and theta_B = theta_E - beta,
the flux ratio is mu_A/mu_B = theta_A/theta_B, and

    dt = (1 + z_l) / (2c) * D_l D_s / D_ls * (theta_A^2 - theta_B^2)

The lens redshift is usually unknown, so we report the delay over a range of
plausible lens redshifts. Real lenses (ellipticity, shear, group/cluster
environment) can differ by a factor of ~2 or more; microlensing and dust also
change the observed flux ratio. Use this only to rank candidates.

Rough scaling: delay grows with separation squared, so a 5" pair has ~50x the
delay of a 0.7" pair. Weeks-to-months delays need separations of ~2" or more.
"""
import numpy as np
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
import astropy.constants as const

COSMO = FlatLambdaCDM(H0=70, Om0=0.3)


def sis_delay_days(sep_arcsec, dmag, z_s, z_l):
    """SIS delay in days for image separation, magnitude difference and redshifts."""
    if not (0 < z_l < z_s):
        return np.nan
    r = 10 ** (0.4 * abs(dmag))                    # theta_A / theta_B
    th_b = np.radians(sep_arcsec / 3600) / (1 + r)
    th_a = r * th_b
    d_l = COSMO.angular_diameter_distance(z_l)
    d_s = COSMO.angular_diameter_distance(z_s)
    try:
        d_ls = COSMO.angular_diameter_distance(z_l, z_s)        # astropy >= 7
    except TypeError:
        d_ls = COSMO.angular_diameter_distance_z1z2(z_l, z_s)
    dt = (1 + z_l) / (2 * const.c) * d_l * d_s / d_ls * (th_a ** 2 - th_b ** 2)
    return dt.to(u.day).value


def delay_range(sep_arcsec, dmag, z_s, z_lens=None):
    """(low, mid, high) delay in days; lens redshift spans 0.3..0.8*z_s unless given."""
    zl = [z_lens] if z_lens else [0.3, 0.5 * z_s, 0.8 * z_s]
    v = [sis_delay_days(sep_arcsec, dmag, z_s, z) for z in zl]
    v = [x for x in v if np.isfinite(x)]
    return (min(v), float(np.median(v)), max(v)) if v else (np.nan,) * 3


if __name__ == "__main__":
    for name, sep, dm, zs in (("DES J0407-5006 (control)", 1.68, 1.25, 1.515),
                              ("EDFS-b_321", 0.66, 1.44, 1.73), ("EDFS-a_239", 0.83, 1.56, 1.467),
                              ("EDFS-Z1", 1.24, 1.01, 1.88), ("EDFS-Z2", 4.63, 0.48, 1.89)):
        lo, mid, hi = delay_range(sep, dm, zs)
        print(f"{name:26s} sep {sep:4.2f}\"  dm {dm:4.2f}  z_s {zs:5.3f}  ->  delay ~{mid:6.1f} d  ({lo:.1f}-{hi:.1f})")
    # published check: DES J0407 has a measured delay
