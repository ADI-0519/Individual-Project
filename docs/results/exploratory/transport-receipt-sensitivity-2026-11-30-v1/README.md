# Exploratory receipt-head sensitivity, v1

Exploratory post hoc descriptive own-record versus other-record sensitivity of frozen receipt-head margins on the completed 29 November transport bank. All four receipt cells are matched on context, I, M, world and name map. No fitting, calibration, threshold tuning, inference or fresh confirmation; no mechanistic, causal or general format-population claim.

Scores are raw frozen logistic margins. Signed own-record effects should be positive under the head's original orientation; other-record effects should be zero for an invariant own-record readout. These are descriptive functional responses of the fixed readout, not interventions on an internal circuit.

All-correction analysis includes independent I/M combinations. Easy and hard strata are retained separately because I=M in easy cases and I=1−M in hard cases.

## Mixed512 matched effects

Means below use all four receipt cells. All correction: 768 receipt panels / 3,072 rows per format; hard: 384 panels / 1,536 rows. Each head has two own and two other conditional edges per panel.

| Model | Stratum | Format | Head | Signed own effect | Signed other effect | Own−other discordant contrast | Mean absolute own / other | Interaction |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama | all_correction | A | B1 | 6.123871 | 0.819576 | 5.304295 | 6.123871 / 0.977489 | 0.208211 |
| llama | all_correction | A | B2 | 8.196047 | 2.298920 | 5.897127 | 8.196047 / 2.332561 | 0.289915 |
| llama | all_correction | B | B1 | 3.650366 | 0.304813 | 3.345553 | 3.650366 / 0.634367 | -0.807621 |
| llama | all_correction | B | B2 | 5.103517 | 0.324673 | 4.778844 | 5.103517 / 0.795559 | 1.079096 |
| llama | all_correction | C | B1 | 1.315327 | 1.529562 | -0.214235 | 1.316903 / 1.529562 | 0.074914 |
| llama | all_correction | C | B2 | 0.385694 | 1.284573 | -0.898878 | 0.512536 / 1.287603 | 0.473965 |
| llama | correction_easy | A | B1 | 5.933957 | 0.688076 | 5.245881 | 5.933957 / 0.907137 | 0.024965 |
| llama | correction_easy | A | B2 | 8.390852 | 2.111944 | 6.278908 | 8.390852 / 2.149176 | 0.773989 |
| llama | correction_easy | B | B1 | 3.570029 | 0.139664 | 3.430365 | 3.570029 / 0.642927 | -0.981215 |
| llama | correction_easy | B | B2 | 5.419315 | 0.234097 | 5.185218 | 5.419315 / 0.904818 | 1.467727 |
| llama | correction_easy | C | B1 | 1.246304 | 1.555648 | -0.309344 | 1.248604 / 1.555648 | 0.169032 |
| llama | correction_easy | C | B2 | 0.309309 | 1.281877 | -0.972568 | 0.470914 / 1.284760 | 0.463971 |
| llama | correction_hard | A | B1 | 6.313784 | 0.951076 | 5.362708 | 6.313784 / 1.047842 | 0.391457 |
| llama | correction_hard | A | B2 | 8.001243 | 2.485896 | 5.515347 | 8.001243 / 2.515946 | -0.194159 |
| llama | correction_hard | B | B1 | 3.730702 | 0.469961 | 3.260741 | 3.730702 / 0.625808 | -0.634028 |
| llama | correction_hard | B | B2 | 4.787720 | 0.415249 | 4.372471 | 4.787720 / 0.686300 | 0.690465 |
| llama | correction_hard | C | B1 | 1.384351 | 1.503476 | -0.119125 | 1.385202 / 1.503476 | -0.019203 |
| llama | correction_hard | C | B2 | 0.462079 | 1.287268 | -0.825189 | 0.554158 / 1.290446 | 0.483959 |
| qwen | all_correction | A | B1 | 5.654564 | 1.152861 | 4.501703 | 5.654564 / 1.219596 | -0.376352 |
| qwen | all_correction | A | B2 | 5.391353 | 0.813108 | 4.578246 | 5.391353 / 1.274080 | 1.662010 |
| qwen | all_correction | B | B1 | 2.840083 | 0.947686 | 1.892397 | 2.840083 / 0.954260 | 0.019073 |
| qwen | all_correction | B | B2 | 3.425945 | 0.310380 | 3.115565 | 3.425945 / 0.717418 | 0.986363 |
| qwen | all_correction | C | B1 | 0.658240 | 1.256267 | -0.598027 | 0.683137 / 1.257272 | 0.383459 |
| qwen | all_correction | C | B2 | 0.285720 | 0.089737 | 0.195983 | 0.484009 / 0.383394 | -0.406895 |
| qwen | correction_easy | A | B1 | 5.440365 | 1.042049 | 4.398316 | 5.440365 / 1.120769 | -0.285996 |
| qwen | correction_easy | A | B2 | 5.550642 | 0.536389 | 5.014253 | 5.550642 / 1.227226 | 2.065551 |
| qwen | correction_easy | B | B1 | 2.887560 | 0.983285 | 1.904275 | 2.887560 / 0.985909 | 0.108611 |
| qwen | correction_easy | B | B2 | 3.498733 | 0.321170 | 3.177563 | 3.498733 / 0.786781 | 1.174851 |
| qwen | correction_easy | C | B1 | 0.737705 | 1.251438 | -0.513733 | 0.743121 / 1.252434 | 0.348284 |
| qwen | correction_easy | C | B2 | 0.302085 | 0.072465 | 0.229619 | 0.491780 / 0.372405 | -0.410536 |
| qwen | correction_hard | A | B1 | 5.868763 | 1.263674 | 4.605089 | 5.868763 / 1.318424 | -0.466708 |
| qwen | correction_hard | A | B2 | 5.232064 | 1.089826 | 4.142238 | 5.232064 / 1.320934 | 1.258469 |
| qwen | correction_hard | B | B1 | 2.792606 | 0.912087 | 1.880519 | 2.792606 / 0.922611 | -0.070466 |
| qwen | correction_hard | B | B2 | 3.353157 | 0.299589 | 3.053568 | 3.353157 / 0.648055 | 0.797876 |
| qwen | correction_hard | C | B1 | 0.578775 | 1.261096 | -0.682320 | 0.623153 / 1.262110 | 0.418635 |
| qwen | correction_hard | C | B2 | 0.269355 | 0.107009 | 0.162346 | 0.476237 / 0.394383 | -0.403254 |

## Mixed512 directions and four-cell rank controls

Signs use exact zero, with no outcome-chosen epsilon. Rank fractions compare the two own-positive cells against the two own-negative cells within each matched panel (four comparisons); ties get half credit. These ranks are invariant to a positive scale or intercept change within that panel. A positive own-minus-other contrast alone is insufficient when both effects point in the wrong direction.

| Model | Stratum | Format | Head | Own edges + / 0 / − | Other edges + / 0 / − | Own / other four-cell rank fraction | Discordant + / 0 / − |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| llama | all_correction | A | B1 | 1536 / 0 / 0 | 1275 / 0 / 261 | 1.000000 / 0.665039 | 768 / 0 / 0 |
| llama | all_correction | A | B2 | 1536 / 0 / 0 | 1480 / 0 / 56 | 1.000000 / 0.731771 | 768 / 0 / 0 |
| llama | all_correction | B | B1 | 1536 / 0 / 0 | 1061 / 0 / 475 | 1.000000 / 0.595378 | 768 / 0 / 0 |
| llama | all_correction | B | B2 | 1536 / 0 / 0 | 1012 / 0 / 524 | 1.000000 / 0.579427 | 768 / 0 / 0 |
| llama | all_correction | C | B1 | 1528 / 0 / 8 | 1536 / 0 / 0 | 0.824219 / 0.923177 | 236 / 0 / 532 |
| llama | all_correction | C | B2 | 1200 / 0 / 336 | 1527 / 0 / 9 | 0.643555 / 0.993490 | 10 / 0 / 758 |
| llama | correction_easy | A | B1 | 768 / 0 / 0 | 600 / 0 / 168 | 1.000000 / 0.640625 | 384 / 0 / 0 |
| llama | correction_easy | A | B2 | 768 / 0 / 0 | 736 / 0 / 32 | 1.000000 / 0.729167 | 384 / 0 / 0 |
| llama | correction_easy | B | B1 | 768 / 0 / 0 | 459 / 0 / 309 | 1.000000 / 0.548828 | 384 / 0 / 0 |
| llama | correction_easy | B | B2 | 768 / 0 / 0 | 461 / 0 / 307 | 1.000000 / 0.550130 | 384 / 0 / 0 |
| llama | correction_easy | C | B1 | 764 / 0 / 4 | 768 / 0 / 0 | 0.804036 / 0.943359 | 87 / 0 / 297 |
| llama | correction_easy | C | B2 | 568 / 0 / 200 | 763 / 0 / 5 | 0.621094 / 0.995443 | 2 / 0 / 382 |
| llama | correction_hard | A | B1 | 768 / 0 / 0 | 675 / 0 / 93 | 1.000000 / 0.689453 | 384 / 0 / 0 |
| llama | correction_hard | A | B2 | 768 / 0 / 0 | 744 / 0 / 24 | 1.000000 / 0.734375 | 384 / 0 / 0 |
| llama | correction_hard | B | B1 | 768 / 0 / 0 | 602 / 0 / 166 | 1.000000 / 0.641927 | 384 / 0 / 0 |
| llama | correction_hard | B | B2 | 768 / 0 / 0 | 551 / 0 / 217 | 1.000000 / 0.608724 | 384 / 0 / 0 |
| llama | correction_hard | C | B1 | 764 / 0 / 4 | 768 / 0 / 0 | 0.844401 / 0.902995 | 149 / 0 / 235 |
| llama | correction_hard | C | B2 | 632 / 0 / 136 | 764 / 0 / 4 | 0.666016 / 0.991536 | 8 / 0 / 376 |
| qwen | all_correction | A | B1 | 1536 / 0 / 0 | 1406 / 0 / 130 | 1.000000 / 0.707682 | 768 / 0 / 0 |
| qwen | all_correction | A | B2 | 1536 / 0 / 0 | 1104 / 0 / 432 | 1.000000 / 0.609375 | 768 / 0 / 0 |
| qwen | all_correction | B | B1 | 1536 / 0 / 0 | 1510 / 0 / 26 | 0.999349 / 0.742188 | 766 / 0 / 2 |
| qwen | all_correction | B | B2 | 1536 / 0 / 0 | 970 / 0 / 566 | 1.000000 / 0.565755 | 768 / 0 / 0 |
| qwen | all_correction | C | B1 | 1443 / 0 / 93 | 1531 / 0 / 5 | 0.733073 / 0.985026 | 41 / 0 / 727 |
| qwen | all_correction | C | B2 | 1077 / 0 / 459 | 891 / 0 / 645 | 0.711263 / 0.549154 | 540 / 0 / 228 |
| qwen | correction_easy | A | B1 | 768 / 0 / 0 | 693 / 0 / 75 | 1.000000 / 0.701172 | 384 / 0 / 0 |
| qwen | correction_easy | A | B2 | 768 / 0 / 0 | 485 / 0 / 283 | 1.000000 / 0.565755 | 384 / 0 / 0 |
| qwen | correction_easy | B | B1 | 768 / 0 / 0 | 759 / 0 / 9 | 0.998698 / 0.745443 | 382 / 0 / 2 |
| qwen | correction_easy | B | B2 | 768 / 0 / 0 | 466 / 0 / 302 | 1.000000 / 0.553385 | 384 / 0 / 0 |
| qwen | correction_easy | C | B1 | 752 / 0 / 16 | 766 / 0 / 2 | 0.753906 / 0.984375 | 22 / 0 / 362 |
| qwen | correction_easy | C | B2 | 549 / 0 / 219 | 446 / 0 / 322 | 0.713542 / 0.542318 | 272 / 0 / 112 |
| qwen | correction_hard | A | B1 | 768 / 0 / 0 | 713 / 0 / 55 | 1.000000 / 0.714193 | 384 / 0 / 0 |
| qwen | correction_hard | A | B2 | 768 / 0 / 0 | 619 / 0 / 149 | 1.000000 / 0.652995 | 384 / 0 / 0 |
| qwen | correction_hard | B | B1 | 768 / 0 / 0 | 751 / 0 / 17 | 1.000000 / 0.738932 | 384 / 0 / 0 |
| qwen | correction_hard | B | B2 | 768 / 0 / 0 | 504 / 0 / 264 | 1.000000 / 0.578125 | 384 / 0 / 0 |
| qwen | correction_hard | C | B1 | 691 / 0 / 77 | 765 / 0 / 3 | 0.712240 / 0.985677 | 19 / 0 / 365 |
| qwen | correction_hard | C | B2 | 528 / 0 / 240 | 445 / 0 / 323 | 0.708984 / 0.555990 | 268 / 0 / 116 |

## Mixed512 conditional signed edge means

Each condition keeps the other record fixed. This exposes interactions that a pooled mean can conceal.

| Model | Stratum | Format | Head | Own given other 0 / 1 | Other given own 0 / 1 |
| --- | --- | --- | --- | ---: | ---: |
| llama | all_correction | A | B1 | 6.019765 / 6.227976 | 0.715470 / 0.923682 |
| llama | all_correction | A | B2 | 8.051090 / 8.341005 | 2.153962 / 2.443878 |
| llama | all_correction | B | B1 | 4.054176 / 3.246555 | 0.708623 / -0.098998 |
| llama | all_correction | B | B2 | 4.563969 / 5.643066 | -0.214875 / 0.864221 |
| llama | all_correction | C | B1 | 1.277870 / 1.352784 | 1.492105 / 1.567019 |
| llama | all_correction | C | B2 | 0.148712 / 0.622677 | 1.047590 / 1.521555 |
| llama | correction_easy | A | B1 | 5.921474 / 5.946440 | 0.675593 / 0.700559 |
| llama | correction_easy | A | B2 | 8.003857 / 8.777847 | 1.724949 / 2.498938 |
| llama | correction_easy | B | B1 | 4.060636 / 3.079421 | 0.630271 / -0.350944 |
| llama | correction_easy | B | B2 | 4.685451 / 6.153178 | -0.499767 / 0.967961 |
| llama | correction_easy | C | B1 | 1.161788 / 1.330819 | 1.471132 / 1.640164 |
| llama | correction_easy | C | B2 | 0.077324 / 0.541295 | 1.049892 / 1.513863 |
| llama | correction_hard | A | B1 | 6.118056 / 6.509513 | 0.755347 / 1.146804 |
| llama | correction_hard | A | B2 | 8.098322 / 7.904163 | 2.582976 / 2.388817 |
| llama | correction_hard | B | B1 | 4.047716 / 3.413688 | 0.786975 / 0.152948 |
| llama | correction_hard | B | B2 | 4.442487 / 5.132953 | 0.070017 / 0.760482 |
| llama | correction_hard | C | B1 | 1.393952 / 1.374749 | 1.513077 / 1.493874 |
| llama | correction_hard | C | B2 | 0.220100 / 0.704059 | 1.045289 / 1.529247 |
| qwen | all_correction | A | B1 | 5.842740 / 5.466388 | 1.341037 / 0.964685 |
| qwen | all_correction | A | B2 | 4.560349 / 6.222358 | -0.017897 / 1.644113 |
| qwen | all_correction | B | B1 | 2.830546 / 2.849619 | 0.938150 / 0.957222 |
| qwen | all_correction | B | B2 | 2.932763 / 3.919127 | -0.182802 / 0.803561 |
| qwen | all_correction | C | B1 | 0.466511 / 0.849970 | 1.064537 / 1.447997 |
| qwen | all_correction | C | B2 | 0.489167 / 0.082273 | 0.293184 / -0.113710 |
| qwen | correction_easy | A | B1 | 5.583363 / 5.297367 | 1.185047 / 0.899051 |
| qwen | correction_easy | A | B2 | 4.517867 / 6.583418 | -0.496386 / 1.569165 |
| qwen | correction_easy | B | B1 | 2.833254 / 2.941865 | 0.928980 / 1.037591 |
| qwen | correction_easy | B | B2 | 2.911308 / 4.086159 | -0.266255 / 0.908596 |
| qwen | correction_easy | C | B1 | 0.563563 / 0.911847 | 1.077296 / 1.425580 |
| qwen | correction_easy | C | B2 | 0.507352 / 0.096817 | 0.277733 / -0.132802 |
| qwen | correction_hard | A | B1 | 6.102117 / 5.635409 | 1.497028 / 1.030319 |
| qwen | correction_hard | A | B2 | 4.602830 / 5.861299 | 0.460592 / 1.719061 |
| qwen | correction_hard | B | B1 | 2.827838 / 2.757373 | 0.947320 / 0.876854 |
| qwen | correction_hard | B | B2 | 2.954219 / 3.752095 | -0.099349 / 0.698527 |
| qwen | correction_hard | C | B1 | 0.369458 / 0.788093 | 1.051778 / 1.470413 |
| qwen | correction_hard | C | B2 | 0.470982 / 0.067728 | 0.308636 / -0.094618 |

## Exact contrasts and controls

Let h00,h01,h10,h11 be a head's margins with (first-reading bit, replacement-reading bit) equal to 00,01,10,11, holding context, I, M, world, names and renderer fixed.

- B1 own: h10−h00 and h11−h01; other: h01−h00 and h11−h10.
- B2 own: h01−h00 and h11−h10; other: h10−h00 and h11−h01.
- Interaction: h11−h10−h01+h00. Discordant own-minus-other is h10−h01 for B1 and h01−h10 for B2; it preserves the number of read reports. Both 00 and 11 cells remain mandatory and reported.
- Every conditional edge, its signed and absolute distribution, all four cell means, 48 context summaries and paired context format changes are retained in results.json.gz. Every matched receipt cell is retained in paired_cells.json.gz.
- All original score rows, strict-zero bits and folds are checked for consistency. Offset remains A/B only. The same formal roster is checked across checkpoints and renderers.
- Encoded case IDs are checked against the compiled formal fields, including the legacy ID's b=second receipt and b1=first receipt. Named sender/reader roles and physical locations are resolved from the exact compiled bank hash bound by the completed native audit; these mappings are retained with every paired panel. This is not independent human semantic validation.

## Limits

This analysis was designed after inspecting completed Nov29 results. It is exploratory and descriptive, with no new primary, significance test, confidence interval, fit, threshold or model call. C jointly changes order, archive layout, instructions and query wording. An effect on the other record cannot isolate order or prove role rebinding, internal representation geometry, information loss or a causal mechanism. I/M, world and names are held fixed within every pair, but the stimulus intervention is on the rendered text and its downstream fixed readout. Raw margin scales are not calibrated across heads, arms or checkpoints. A future isolated layout-by-order study requires separately frozen contrasts, fresh contexts and qualified behavioral controls. Current Nov30 qualification outputs were not inputs.

The full numerical artifact contains A512, Mixed512, Ahalf256 and the defined A/B Offset arm. Completed inputs and producer artifacts were not modified.

Offset/Ahalf256 within-renderer control (llama): 18,432 edge/swap/interaction values checked; maximum absolute difference 8.88178e-16. The 1e−12 arithmetic identity tolerance is separate from the exact-zero scientific sign counts.
Offset/Ahalf256 within-renderer control (qwen): 18,432 edge/swap/interaction values checked; maximum absolute difference 8.88178e-16. The 1e−12 arithmetic identity tolerance is separate from the exact-zero scientific sign counts.
