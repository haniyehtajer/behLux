-- Cool giants (3000 K < Teff < 5500 K, logg < 3) with radial velocities
-- and well-measured astrometry.
--
-- Translated from the Gaia DR3 ADQL query on gaiadr3.gaia_source:
--   teff_gspphot -> teff   (DR4: astrophysical parameters, see ap_origin; here 'ap_xp')
--   logg_gspphot -> logg
SELECT
    source_id,
    ra,
    dec,
    pmra,
    pmdec,
    parallax,
    radial_velocity,
    phot_g_mean_mag,
    phot_bp_mean_mag,
    phot_rp_mean_mag
FROM gaia_source
WHERE teff > 3000
  AND teff < 5500
  AND logg < 3
  AND parallax > 0
  AND radial_velocity IS NOT NULL
  AND parallax_over_error > 5
  AND ruwe < 1.4
