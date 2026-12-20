# Energy plan — Amendment 1 (18-12-2026 13:55 ICT, before the second campaign)

> Clean copy of the frozen original (sha256 b3e8c03bd8a5f65e40429c72cd8dcb2e73715525999dc8dd3a1f218dfda1aa0f, frozen 2026-12-18). The original is not distributed; it matches this hash, and the timestamped original commit is available to the editor and reviewers on request. Internal planning labels were replaced by plain descriptions; no hypothesis, threshold, scoring rule or exclusion rule was added, removed or softened.

Plan: `results/p12/ENERGY_PLAN.md` (sha256 of the original `aae1e6ef7c1ff109333d76ddb7e9e6a75adc9cd24c14bf4017d62c8e9b5f393c`, commit 5f62c23).
This amendment is hashed (in its `.sha256` file) and committed before the first run of the second campaign.
Everything not named here stays as in the plan (configurations, repeats, seed 28 shuffle, warm-up, 10-minute windows, cool-down,
quantities, analysis, the three pre-written readings).

## Why
The first campaign (`raw/campaign_20261218_113109_*`, started 11:31, stopped by me at 13:43 during run 8 of 42; 7 runs complete)
read each decoded frame from the board's NVMe (`np.load`). The 16.3 GB of decoded frames do not fit the board's 7.6 GB memory, so
file reading stalled the paced loop: the measured window of 18 000 frames took 682 s for `idle` (no inference at all) instead of
600 s, and 600 s vs 770 s for two repeats of the same configuration (`periodic_orb_lite_diff`), with VDD_IN energy 4437 J vs 5390 J.
Per-run variation from I/O stalls was therefore of the order of 20 %, larger than the gate–periodic differences the plan asks about,
and not a property of either policy. These 7 runs are kept on file as an aborted campaign and are **not analysed** (no energy
number from them is reported or was used to choose this amendment; only wall times and the idle run's wall time were looked at).

## What changes
1. **Frames held in memory.** The harness (`--ram`) decodes the frames of the replay into process memory once before the campaign;
   the paced loop only references them (no file I/O inside any measured window). This is the stand-in for decoded camera frames
   the plan intended.
2. **Subset that fits in memory, fixed by one rule.** `code/p12/p12_make_schedules.py --ram-gb 3.5` keeps, of every one of the 10
   moving test-dev sequences, the first ⌊f·n_s⌋ frames with one fraction f = 3.5 GB / 16.28 GB = 0.215 for all sequences
   (all sequences and native resolutions kept; 943 frames, 3.48 GB; 47–215 frames per sequence). The measured window of 18 000
   frames loops over these 943 frames (≈ 19 passes); the cue's previous frame is reset at each sequence start as before.
3. **Matched cost recomputed on the subset.** Gate decisions are the same per-frame decisions (frozen θ, R; refresh phase = 0)
   restricted to the kept frames. a_G on the subset: raw 0.129, border 0.097, ORB-lite 0.039, tiny 0.151 (full replay: 0.173,
   0.120, 0.039, 0.113); periodic stride S = 1/(a_G + c_bench) recomputed, periodic fractions 0.230, 0.205, 0.238, 0.312.
   Output `results/p12/schedules_a1.json` (sha256 in the commit). The committed `schedules.json` is unchanged (regenerated
   byte-identical apart from a new `subset: null` key, verified and restored).
4. **Reporting.** S8 states the subset rule and that the first campaign was stopped for I/O stalls and not analysed.

## Shake-out (not reported)
`--smoke --ram --schedules schedules_a1.json` at 13:46–13:49: both configurations held the frame rate (wall 20.0 s and 20.1 s for
600 frames). Expected end of the second campaign ≈ 01:00–03:00 ICT 19-12 (queue window to 19-12 12:00).
