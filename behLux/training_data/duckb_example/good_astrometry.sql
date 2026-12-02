-- Stars with reliable 5/6-parameter astrometry and BP-RP colour,
-- with absolute G magnitude from the parallax (only meaningful where parallax_over_error is high).
SELECT
    source_id,
    ra,
    dec,
    parallax,
    parallax_over_error,
    phot_g_mean_mag,
    bp_rp,
    phot_g_mean_mag + 5 * log10(parallax / 100) AS abs_g,  -- parallax in mas
    ruwe,
    radial_velocity,
    teff
FROM gaia_source
WHERE NOT unreliable_astrometry
  AND ruwe < 1.4
  AND parallax_over_error > 5
  AND bp_rp IS NOT NULL
ORDER BY parallax DESC
