# PREREG_28_v2_FREEZE — stage-1 freeze, VisDrone2019-VID confirmatory test

> Clean copy of the frozen original (sha256 3eb027b788e421e30d6bd4f3a57ba3e16d0c8e6f071f2651a2098edaf1cb074c, frozen 2026-12-12). The original is not distributed; it matches this hash, and the timestamped original commit is available to the editor and reviewers on request. Internal planning labels were replaced by plain descriptions; no hypothesis, threshold, scoring rule or exclusion rule was added, removed or softened.

- Time: 2026-12-12 (local machine clock at hashing 21:16 +0700). Base commit before the freeze commit: `02b6b34a564519a73324dc73d19f8bd266c5bba7`.
  Tag `prereg-28-v2` (local only) points to the commit that contains this file.
- State at freeze: no detector and no cue has been run on any VisDrone frame; no test-dev pixel decoded (JPEG headers only);
  annotations of all splits read for counts.
- Env: Python 3.11.9 (.venv), OpenCV 5.0.0, pandas/pyarrow as in `results/p2/bench_real/env_p2.json`.
- Stage 2 (sec. 8 of PREREG_28_v2.md) is frozen separately with tag `prereg-28-v2-stage2` before test-dev is dumped.
- Data zips: sha256 in `DATA_SOURCES.md` (train `3d7ddd22…`, val `0e1b4448…`, test-dev `5026e6b7…`).

## sha256 of frozen files

| file | sha256 | bytes |
|---|---|---|
| `PREREG_28_v2.md` | `6a9d0f404c435d8256d652eca0f8e36e516c46a357eb7280547d74bc19b155e0` | 14215 |
| `results/p8b/predictions_v2_stage1.csv` | `be099ea5b4279a7a7ee327e500d9d1de3f6136062e35dd6cac5ef04e205fa2b2` | 18989 |
| `results/p8b/predictions_v2_stage1.json` | `c786a4b5e76384bcf271e8cd0f849544a8c96d2060e82ab47dd3dfce5b74129d` | 43208 |
| `results/p8b/p0_visdrone.json` | `a6cbd8950a34c7dcae87903d1192966f77c0024998dc32e9082d754309dfaa3f` | 20515 |
| `results/p8b/p0_strata_main_VEHICLE_p0.csv` | `25b06ce6496d1b266482d4b933e74fe09f208a5a812a827933666c841e3600d0` | 2494 |
| `results/p8b/p0_strata_sens_4wheel.csv` | `084879eec7fe3abf19db5d2c99b1db3eb935c63e073ba5c4d28421f761e2b393` | 2338 |
| `results/p8b/ego_visdrone.json` | `c54b32f86d97a651ad316f58d7c1299da16a3142c9574329d498663fc25412fe` | 3436 |
| `results/p8b/ego_visdrone.csv` | `0f2eebb27e66f3a0174ac18237e8263353df51844a84906049465f6b0cdf6ccc` | 8318 |
| `results/p8b/deadlines_prior_uavdt.csv` | `f0c5d472745f7a7aef6d1f1441043b1f1a71c8a7f3db7cd23735747d4370057c` | 2009 |
| `results/p8b/p0/egomotion_samples_visdrone_trainval.parquet` | `a509b92cac8b7c0efffa25061471d4bdc6b44cc33ceca80da888bfc944c364a4` | 220559 |
| `results/p8b/p0/egomotion_seq_visdrone_trainval.parquet` | `7305e955ff58aab745aa2f536c40280b6287a95afaf04b98accc757c1a0feae7` | 6362 |
| `results/p8b/p0/events_E0_visdrone.parquet` | `c2bd5832ad69a1a3403f7b262305b51c5bfc2e827626fb01c769bb492a3202f7` | 10194 |
| `results/p8b/p0/events_E1_visdrone.parquet` | `61c25f2633d2e2691f225280dd4b4940091ba172b0a7ac7372bf3fd1e3efe354` | 174021 |
| `results/p8b/p0/events_E2_visdrone.parquet` | `cfdb74ab09edc7b7ff42977271ca1043790fe968e87132c206fbdae41812a9b0` | 261483 |
| `results/p8b/p0/events_E3_arrival_visdrone.parquet` | `406b1c1bce752cb5e48b83b5428515dd91bef206435d4f56eb3c18530f8e98ab` | 6407 |
| `results/p8b/p0/events_E3_visdrone.parquet` | `dc8132ec0fdfc765def52003dadd32f228bfa75513b4ef8a98d2fbb7bd1d2bf2` | 141612 |
| `results/p8b/p0/frames_visdrone.parquet` | `02f9a1b868ce7b8956dd3199902b3c3d50888ca981c15cd5ed88deb09dc9359d` | 88117 |
| `results/p8b/p0/rows_visdrone.parquet` | `6edcd91534c67cf5dd0a5a1c9cd2a3aae15e6c769ad94c8a68d3ba2566cadb37` | 13937407 |
| `results/p8b/p0/tracks_visdrone.parquet` | `505c1d273489b479bbdcb07d3c59fccb7961a83f964f506593d78b18c1327ab4` | 231398 |
| `results/p8b/p0/parse_visdrone.json` | `68789c2dafe7d0c87c50593e9718cd7fa3fb34097af8646e190d7faa5e8d063d` | 22116 |
| `code/p8b/p8b_p0_visdrone.py` | `71230dfb70e8d97f9a8a1d5d27f9e85fd5b75267c9c42542db7c867be28e0da4` | 14292 |
| `code/p8b/p8b_prereg_v2.py` | `d8325e002d8a9ea24afc6e7ce1caf45c609b1e69cb5b48dc14a62dbc4bf17eb9` | 8267 |
| `code/p8b/p8b_render_p0.py` | `9eaef4e3c87a3d4cf429a982f841abb8420bd5bdc91bef5e63ed972fe0e77e87` | 1644 |
`results/p8b/p0/rows_visdrone.parquet` (14 MB) is git-ignored like the v1 rows files; its hash above is the record.
