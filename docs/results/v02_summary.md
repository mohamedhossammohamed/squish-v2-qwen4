# S.Q.U.I.S.H. v2 (`v0.2 / Beta 2`) Evaluation Summary

- **SweetSpot + Engram-3B Total Size:** `19.6927 GiB` (`12.242 GiB` backbone at `3.0013 BPW` + `7.451 GiB` Engram-3B), strictly smaller than `Unsloth UD-IQ1_S` (`19.811 GiB`).
- **SweetSpot + Engram-2.5B Total Size:** `18.501 GiB` (`12.242 GiB` backbone + `6.259 GiB` Engram-2.5B).
- **Ultra + Engram-3B / Engram-2.5B:** `17.553 GiB` / `16.361 GiB` (`10.103 GiB` backbone at `2.4768 BPW`).

## Primary KLD Curve (`n = 13,931` Frozen Anchor Tokens) & Clean Held-Out Code PPL (`n = 1,449`)

| Model / Baseline | Size (GiB) | Overall KLD `[95% CI]` | Top-1 Flip | Reasoning | Code | Prose (WT-2) | Long-8K | Clean Code PPL |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SQUISH-v2 Ultra (v0.2) + Engram-2.5B` | `16.361` | `0.1288` `[0.1210, 0.1378]` | `6.47%` | `0.1344` | `0.0546` | `0.5089` | `0.0079` | `2.1412` |
| `SQUISH-v2 Ultra (v0.2) + Engram-3B` | `17.553` | `0.1307` `[0.1226, 0.1398]` | `6.47%` | `0.1402` | `0.0567` | `0.5150` | `0.0079` | `2.1224` |
| `SQUISH-v2 SweetSpot (v0.2) + Engram-2.5B` | `18.501` | `0.0956` `[0.0889, 0.1032]` | `5.37%` | `0.0863` | `0.0207` | `0.3957` | `0.0054` | `1.9811` |
| `SQUISH-v2 SweetSpot (v0.1) + Engram-3B` | `20.412` | `0.1308` `[0.1223, 0.1395]` | `6.46%` | `0.1750` | `0.0191` | `0.5343` | `0.0107` | - |
| `SQUISH-v2 Ultra (v0.1) + Engram-3B` | `18.537` | `0.1587` `[0.1490, 0.1690]` | `7.05%` | `0.2372` | `0.0302` | `0.6491` | `0.0096` | - |
| `SQUISH-v2 SweetSpot (v0.2) + Engram-3B` | `19.693` | `0.0938` `[0.0872, 0.1011]` | `5.35%` | `0.0856` | `0.0202` | `0.3881` | `0.0053` | `1.9578` |
| `Unsloth UD-IQ1_S` | `19.811` | `0.1148` `[0.1078, 0.1224]` | `6.23%` | `0.1074` | `0.0202` | `0.4814` | `0.0054` | - |
| `Unsloth UD-IQ2_XXS` | `21.790` | `0.0835` `[0.0780, 0.0889]` | `5.15%` | `0.0765` | `0.0121` | `0.3483` | `0.0053` | - |

## Paired Bootstrap 95% CIs (`n = 13,931`)

- **`v02_sweetspot_3b - ud_iq1_s`:** `dKLD = -0.02102 [-0.02610, -0.01535]`, `dFlip = -0.88pp [-1.23, -0.53]`
- **`v02_sweetspot_25b - ud_iq1_s`:** `dKLD = -0.01920 [-0.02421, -0.01370]`, `dFlip = -0.86pp [-1.22, -0.52]`
- **`v02_sweetspot_3b - ud_iq2_xxs`:** `dKLD = +0.01033 [+0.00543, +0.01548]`, `dFlip = +0.20pp [-0.11, +0.57]`
- **`v02_sweetspot_3b - v01_sweetspot_3b`:** `dKLD = -0.03705 [-0.04257, -0.03182]`, `dFlip = -1.11pp [-1.45, -0.77]`
- **`v02_ultra_3b - v01_ultra_3b`:** `dKLD = -0.02801 [-0.03407, -0.02188]`, `dFlip = -0.58pp [-0.93, -0.20]`
- **`v02_ultra_25b - v01_ultra_3b`:** `dKLD = -0.02985 [-0.03609, -0.02366]`, `dFlip = -0.57pp [-0.91, -0.20]`
- **`v02_sweetspot_25b - v02_sweetspot_3b (Engram ROI)`:** `dKLD = +0.00182 [-0.00032, +0.00409]`, `dFlip = +0.02pp [-0.17, +0.22]`
- **`v02_ultra_25b - v02_ultra_3b (Engram ROI)`:** `dKLD = -0.00184 [-0.00373, +0.00012]`, `dFlip = +0.01pp [-0.19, +0.21]`

## Clean Held-Out Code Check (`6` HumanEval test + `6` MBPP test, `1,449` tokens)

| Config | Overall NLL `[95% CI]` | Overall PPL | HumanEval PPL (`911` tok) | MBPP PPL (`538` tok) |
| :--- | :--- | ---: | ---: | ---: |
| `v02_sweetspot + Engram-3B` | `0.6718` `[0.5735, 0.7761]` | `1.9578` | `1.2452` | `4.2129` |
| `v02_sweetspot + Engram-2.5B` | `0.6836` `[0.5845, 0.7897]` | `1.9811` | `1.2635` | `4.2426` |
| `v02_ultra + Engram-3B` | `0.7525` `[0.6557, 0.8576]` | `2.1224` | `1.3205` | `4.7401` |
| `v02_ultra + Engram-2.5B` | `0.7613` `[0.6697, 0.8644]` | `2.1412` | `1.3420` | `4.7231` |

## v0.2 Compute Unit (CU) Ledger

| Stage | GPU | Wall (s) | API Delta (CU) | Est. (CU) | Balance After | Leak? |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `v02_gate1_dryrun` | T4 | 1471.0 | 0.3300 | 0.5394 | 184.52 | 0 |
| `v02_gate1_dryrun_v2` | T4 | 2773.0 | 0.7800 | 1.0168 | 183.74 | 0 |
| `v02_gate2_full_40layer` | T4 | 11000.0 | 4.0600 | 4.0333 | 179.68 | 0 |
| `v02_gate3_kld_suite` | T4-highmem | 486.9 | 0.1200 | 0.2935 | 179.56 | 0 |
| `v02_gate3_kld_suite_v2` | L4 | 327.7 | 0.1100 | 0.2485 | 179.45 | YES |
| `v02_gate3_kld_suite_v3` | unknown | 496.0 | 0.0000 | 0.0000 | 179.45 | 0 |
| `v02_gate3_kld_suite_v3` | L4 | 5684.0 | 4.3100 | 4.3104 | 175.14 | 0 |
| `v02_gate3_ultra_eval` | L4 | 2109.9 | 1.6000 | 1.6000 | 173.54 | 0 |

**Total `v0.2` Spend:** `11.31 CU` API-verified (`12.0419 CU` rate-estimated) vs `30.00 CU` cap (`28.00 CU` pre-flight buffer). Final `Active assignments: 0`.
