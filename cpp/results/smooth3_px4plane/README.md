# Sideslip 20 with body rates or the stall margin, and sideslip 40 (PX4 advanced_plane, tracking, wind and thermals)

Savio job 41790228, `slurm/tracking_px4plane_smooth3.slurm` at commit e8a632b: the simple reward of
[`smooth2_px4plane/`](../smooth2_px4plane/README.md), every variant on the point that drifts with the mean wind and with
its weights ramped from 1M to 3M steps, 4 variants, 4 seeds each, 8 M steps, 31 to 46 min per run on one core. The
stall margin `--alpha-weight` is constant over the training. Each best actor flies the 100 disturbed and the 100 calm
test flights of 120 s with `evaluate_smoothness`, on the ground-fixed and on the air-relative point. Tables made with
`python tools/summarize_smooth.py results/smooth3_px4plane`. The stored rewards agree with the recomputed ones within
4.7e-6 in all 16 runs, and the ramped weights reach their final values.

| Variant | Options |
| --- | --- |
| `beta20_rate1_air` | `--sideslip-weight 20 --rate-weight 1 --smooth-ramp 1000000 3000000 --reference-air-relative` |
| `beta40_air` | `--sideslip-weight 40 --smooth-ramp 1000000 3000000 --reference-air-relative` |
| `beta20_alpha10_air` | `--sideslip-weight 20 --alpha-weight 10 --smooth-ramp 1000000 3000000 --reference-air-relative` |
| `beta20_alpha30_air` | `--sideslip-weight 20 --alpha-weight 30 --smooth-ramp 1000000 3000000 --reference-air-relative` |

## Disturbed test flights, mean of the 4 seeds

Ground-fixed point, with `base` of job 41761071 and `beta20_air` of job 41775052 for comparison:

| Variant | Success | RMSE | Mean sideslip | Max sideslip | Body rates | Command rate | Roll std | Failures (of 400) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `base` (41761071) | 88% | 5.14 m | 11.3° | 30° | 62°/s | 0.123 | 13.5° | airspeed 27, alpha 20, position 3 |
| `beta20_air` (41775052) | 85% | 3.71 m | 4.7° | 16° | 59°/s | 0.146 | 12.4° | airspeed 39, alpha 20, position 2 |
| `beta20_rate1_air` | 86% | 3.45 m | 3.8° | 15° | 43°/s | 0.158 | 13.2° | airspeed 37, alpha 14, position 4 |
| `beta40_air` | 87% | 3.29 m | 3.4° | 15° | 60°/s | 0.237 | 15.7° | airspeed 32, alpha 19, position 1 |
| `beta20_alpha10_air` | 86% | 4.32 m | 4.2° | 18° | 84°/s | 0.181 | 17.7° | airspeed 26, alpha 22, position 10 |
| `beta20_alpha30_air` | 87% | 3.74 m | 4.6° | 17° | 53°/s | 0.157 | 12.9° | airspeed 38, alpha 14, position 1 |

Air-relative point (the task they are trained on):

| Variant | Success | RMSE | Mean sideslip | Max sideslip | Body rates | Command rate | Roll std | Failures (of 400) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `beta20_rate1_air` | 95% | 3.44 m | 3.9° | 14° | 39°/s | 0.136 | 13.1° | airspeed 8, alpha 8, position 3 |
| `beta40_air` | 94% | 3.19 m | 3.4° | 14° | 54°/s | 0.222 | 15.1° | alpha 13, airspeed 9 |
| `beta20_alpha10_air` | 94% | 4.20 m | 4.2° | 18° | 81°/s | 0.157 | 17.9° | alpha 13, position 6, airspeed 2, low_altitude 1 |
| `beta20_alpha30_air` | 95% | 3.71 m | 4.7° | 17° | 49°/s | 0.134 | 12.8° | alpha 12, airspeed 7 |

In calm air every variant completes 99 to 100% of the flights; `beta40_air` has the lowest RMSE (2.91 m),
`beta20_rate1_air` the lowest body rates (36°/s).

- `beta20_rate1_air` improves on `beta20_air` on every measure but the command rate: body rates 43 instead of
  59°/s, sideslip 3.8 instead of 4.7°, 14 stalls instead of 20, 3.45 m of RMSE, on every seed (sideslip 2.6 to
  5.2°, body rates 29 to 53°/s). With $w_\omega = 1$ the body-rate term no longer brings the sideslip back, as
  $w_\omega = 2$ did with $w_\beta$ = 5 or 10.
- `beta40_air` has the least sideslip (3.4°) and the commands change 60% more than with $w_\beta = 20$.
- The stall margin does not raise the success. With $w_\alpha = 10$ every measure is worse; with $w_\alpha = 30$
  the stalls drop from 20 to 14 and the airspeed failures rise as much. The disturbed failures (about 13%) come from
  the strongest gusts, where avoiding the stall costs the airspeed.
- With 4 seeds, differences of a few points of success or a few tenths of a meter are within the spread between seeds.

Next: `slurm/tracking_px4plane_smooth4.slurm` adds the closeness bonus of the precision recipe to `beta20_rate1_air`.

## Files

`<variant>/seed<k>/`, for each of the 16 runs, the same files as in [`smooth_px4plane/`](../smooth_px4plane/README.md#files).
Not committed (size): the actors (`actor.h`, `best_actor.h`) and the recorded flights (`flights_*.csv`).
