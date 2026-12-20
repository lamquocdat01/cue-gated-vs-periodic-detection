# HASHES — frozen originals and the files distributed here

The pre-registrations, the theory frozen with the first pre-registration, the two post hoc plans and the freeze
manifests were frozen by sha256 before the data they govern were read. The originals are
not distributed. This repository holds English translations or clean copies of them; each copy states the sha256 of its
original in its first lines. **The originals match the hashes below, and the timestamped original commits are provided to
the editor and reviewers on request.** No hypothesis, threshold, scoring rule or exclusion rule was added, removed or
softened in a copy.

## Frozen documents

| file here | sha256 of the original | frozen | tag / commit |
|---|---|---|---|
| `PREREG_28.md` | `81c19b43473e54d9be13be4e7ecaebbaab9e35d479f6027b247afc6b0a3640ab` | 2026-10-01 | tag prereg-28-v1, commit 5cfe901 |
| `PREREG_28_DRAFT.md` | `67f3fcc548360be92756fef02f2031a2ebde8bc22b91b5ace456ee9917834645` | 2026-10-01 | tag prereg-28-v1, commit 5cfe901 |
| `PREREG_28_FREEZE.md` | `8b99819850e79e54ec63d64a8086e2914b69404bddbc835ab2d21d0878a147be` | 2026-10-01 | tag prereg-28-v1, commit 5cfe901 |
| `THEORY_28.md` | `f3a949964c171d04005b2d19dc67bdfb07e5a272ff911292a08422963ef2c15b` | 2026-10-01 | tag prereg-28-v1, commit 5cfe901 |
| `PREREG_28_v2.md` | `6a9d0f404c435d8256d652eca0f8e36e516c46a357eb7280547d74bc19b155e0` | 2026-12-12 | tag prereg-28-v2, commit 95518ab |
| `PREREG_28_v2_FREEZE.md` | `3eb027b788e421e30d6bd4f3a57ba3e16d0c8e6f071f2651a2098edaf1cb074c` | 2026-12-12 | tag prereg-28-v2, commit 95518ab |
| `PREREG_28_v2_AMENDMENT_1.md` | `942cc783f3d4ef959b9c7bc2f65e44ab8886bb15b5c5d7bb0c08b6ad722f9cd9` | 2026-12-13 | tag prereg-28-v2.1, commit 0fb7a83 |
| `PREREG_28_v2_STAGE2_FREEZE.md` | `6ae5464040dc3b8e6f4c204da993ea565eb94e6b8e25650e1fe6d9fe62353fac` | 2026-12-13 | tag prereg-28-v2-stage2, commit 8729a2a |
| `results/p11/SENSITIVITY_PLAN.md` | `5b89d11fd7333199e185ed2ae534613bb9fd8b00d86fa022209e326dd15c2bf2` | 2026-12-18 | commit dfc9059 (post hoc plan, hashed before test-dev was read) |
| `results/p12/ENERGY_PLAN.md` | `aae1e6ef7c1ff109333d76ddb7e9e6a75adc9cd24c14bf4017d62c8e9b5f393c` | 2026-12-18 | commit 5f62c23 (descriptive plan, hashed before the first board run) |
| `results/p12/ENERGY_PLAN_AMENDMENT_1.md` | `b3e8c03bd8a5f65e40429c72cd8dcb2e73715525999dc8dd3a1f218dfda1aa0f` | 2026-12-18 | commit 515d9ff |

## Files whose hashes the frozen documents list

Code copies keep every code token of the original (except the three hash checks listed after the table): only comments, docstrings and printed messages were translated
(checked by comparing abstract syntax trees with string constants masked). Result files keep every key and value; only
free-text notes were translated. Three scripts gained an explicit, printed skip of a hash check when the frozen original
is absent (listed after the table).

| file | sha256 of the frozen original | listed in | distributed copy |
|---|---|---|---|
| `PREREG_28.md` | `81c19b43473e54d9be13be4e7ecaebbaab9e35d479f6027b247afc6b0a3640ab` | PREREG_28_FREEZE.md | English translation / clean copy (see table above) |
| `PREREG_28_DRAFT.md` | `67f3fcc548360be92756fef02f2031a2ebde8bc22b91b5ace456ee9917834645` | PREREG_28_FREEZE.md | English translation / clean copy (see table above) |
| `PREREG_28_v2.md` | `6a9d0f404c435d8256d652eca0f8e36e516c46a357eb7280547d74bc19b155e0` | PREREG_28_v2_FREEZE.md, PREREG_28_v2_STAGE2_FREEZE.md | English translation / clean copy (see table above) |
| `PREREG_28_v2_AMENDMENT_1.md` | `942cc783f3d4ef959b9c7bc2f65e44ab8886bb15b5c5d7bb0c08b6ad722f9cd9` | PREREG_28_v2_STAGE2_FREEZE.md | English translation / clean copy (see table above) |
| `THEORY_28.md` | `f3a949964c171d04005b2d19dc67bdfb07e5a272ff911292a08422963ef2c15b` | PREREG_28_FREEZE.md | English translation / clean copy (see table above) |
| `code/p11/p11_sensitivity.py` | `95cba2ecb45dd9ac1e20212de5d9ac5300338f03528a02f055c4580d5272243b` | SENSITIVITY_PLAN.md | exported copy with export edits (path placeholders, or a journal name removed from a comment; last table) (relative to that copy); comments in English; code change listed below |
| `code/p2/p2_audit_prebirth.py` | `272d160773e3aed438bb91f7d21ac15c1f9a7905dc03c5c68360709950e438fa` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_bench_c_real.py` | `bd87409655f2ff6c56b40c02ae119b54162432a05258f3db7000b1ff16b1366a` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_check_tex_numbers.py` | `70e0359d06d63677990e8f0b9006d8478378f22d7b0465324d63f048473a703b` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_crosscheck_exports.py` | `ec0513323472f71074ebc5dd4743b0b69841b7a4aa5ae1e20b7bec3eb54f5da4` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_cue_trace.py` | `0167cb7efd5ef428064ca4c32a20ff46aa17c96c9a38efee7870e3316b9e42f1` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_cues.py` | `c660f5a36ab0952078134864d74624c5e03a5fc519c117fff14ee2f6ea2c5fea` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_detector_recall.py` | `031f2fba12787603ef7fa63028597ab9304bdc89f202ec8a97e925c66d87ad9f` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_dump.py` | `6bde657d29ce8a7f0ce08b390bedb189ed85133c46e1da186babb0f8ae8775e5` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_dump_summary.py` | `81d9dba0e9ad76985696664adc7456b2ee831b3bb2d7a19d52572594c9fad92d` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_estimate_channel.py` | `e684a52ec3aa847b299df3997b4f83734c886ecaf1d6cb16b0442f0d1b8ebe15` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_export_local_reference.py` | `bcbdfd88cab7ada720322f831c417465c3b645180c852d92d7dba77321540558` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_figures.py` | `86ed2347cc3c13fee04fe76988a117056305cd3042943bbbdcf46c47fde0dc44` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_frames.py` | `e43013141c17b6546502f40e0eebd54473485c950891d5a8c96e7206138425c9` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_numbers.py` | `2180f3ee1f5a9564a745ae180daec3a0d5915404d145071c6bee7402841bb13e` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_prereg_build.py` | `3d64941ddcd92e200d5d0a59590de9fbba5fdd4703bf7f8f1906db89ff2ec59c` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_prereg_score.py` | `54b85c0cad923d74593083f081ce811aec72690daf731251283d4ca772abd8a4` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_prereg_simtest.py` | `4ca178f65dd7389317a3ab77863549d5cd73693308898a5fd53647bf6fd355f4` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_scene_overlap.py` | `345fd7ccd053242616abf876f6bf1468370ad9073e9aadf8098f53ca6cd8a58e` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/p2_unzip_uavdt.py` | `a28ca8854a55fd5d65c6d9e2e5982ccaa691224cc305697caa6aca6b130217d5` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_dump_schema.py` | `ff0ead53d32107c1467c66cb059dca597c7d19083fd00328fc92dd20dd0db159` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_engine.py` | `0c7b5e20fb248d4956a443a3b1bb03d35475b65785d597a1dbeba07c49e512f0` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_match.py` | `417e3155dec138802aa095bdefd12ce2b2e778d22b6a70b79ef06159b9c60d7d` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_mstar_check.py` | `0cf2a8af964a47a0a31c5905fbc96cc95ae0d2770c2cd68484d927d1559c6104` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_mstar_iso.py` | `0ba464435f2af93e290364292a5e2bb4e15cdbc9a658d220b0394a6881dc42f2` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_multilook_check.py` | `1f8c73784e66d7489e0457d16b332e89b0c8c2c586f5a9889f1974964d5a55fc` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_sim_detector.py` | `16bc8e624d1932ba497c4bf4c04a02b2c65eb6ba77aa5d08f591ba4d5cc306b5` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_sim_report.py` | `33f5700f7e8049b8ff71072ca5c1101b7039d1e74e74c673f69129299738e203` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_sim_run.py` | `032cad9ec02485823db128e18a8b3e4e38812107cf641d18397937274647b742` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_stats.py` | `c8814b8939ab079cf0df406b1e2617310341e63b1d17e33c707fdcd3d2b3429e` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p2/replay/p2_tail_analysis.py` | `9ec5e09d83dc8840311441d420215e412ac3e486887a7c3053e36e9c345516d4` | PREREG_28_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p8b/p8b_p0_visdrone.py` | `71230dfb70e8d97f9a8a1d5d27f9e85fd5b75267c9c42542db7c867be28e0da4` | PREREG_28_v2_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p8b/p8b_prereg_v2.py` | `d8325e002d8a9ea24afc6e7ce1caf45c609b1e69cb5b48dc14a62dbc4bf17eb9` | PREREG_28_v2_FREEZE.md, PREREG_28_v2_STAGE2_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p8b/p8b_render_p0.py` | `9eaef4e3c87a3d4cf429a982f841abb8420bd5bdc91bef5e63ed972fe0e77e87` | PREREG_28_v2_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p8c/p8c_bench_c.py` | `49ff473d7a8b8f03cdab8fed77c88137943958690cb43c742856c6a955af3f2f` | PREREG_28_v2_STAGE2_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p8c/p8c_engine.py` | `193438ad5d0b7f89e4325ecf6269bd153f8c79ddb13d2c20a31ff0964cb7e41f` | PREREG_28_v2_STAGE2_FREEZE.md | frozen file plus the documented post-opening change (RESULTS_28_V2.md sec. 9) (relative to that copy); comments, docstrings and messages in English; code identical (AST check) |
| `code/p8c/p8c_engine.py` | `205f5dae69fa725d114bc7da8f57f9aff0aa367a2e9545955c301e88f2b9153a` | SENSITIVITY_PLAN.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p8c/p8c_run.py` | `d75369f74591fdcd65de630ad7757d54835185170a59fa8f734f2441d398b5c0` | PREREG_28_v2_STAGE2_FREEZE.md | exported copy; comments, docstrings and messages in English; code identical (AST check) |
| `code/p8c/p8c_scene_overlap.py` | `9e4297430512dea042bdaa09271517fa0c5addc16f6b727cd0686209fa372763` | PREREG_28_v2_STAGE2_FREEZE.md | frozen file plus the documented `--out` option (RESULTS_28_V2.md sec. 11) (relative to that copy); comments, docstrings and messages in English; code identical (AST check) |
| `code/paths.py` | `218eb6dbce3394aa66103decf42db986e3019136b1fe70b4e9f1e82cc533f5ee` | PREREG_28_FREEZE.md | exported copy with export edits (path placeholders, or a journal name removed from a comment; last table) (relative to that copy); comments, docstrings and messages in English; code identical (AST check) |
| `code/theory_checks.py` | `4ea102e2fb7386dbd44d6e4ca977b64ea67ec29ef4e75fe9be3635ab70e1c6dd` | SENSITIVITY_PLAN.md | exported copy with export edits (path placeholders, or a journal name removed from a comment; last table) (relative to that copy); comments, docstrings and messages in English; code identical (AST check) |
| `results/p11/train_lowbudget_list.csv` | `a9461aeb2ea8be01a60a686e5e3ba38ea1c13faab459bc1643d009f376386016` | SENSITIVITY_PLAN.md | identical |
| `results/p11/train_selections.csv` | `2e9721513c03c0014d64ab5ea9d511b062c8a9f383a387174019a35d76342a7a` | SENSITIVITY_PLAN.md | identical |
| `results/p11/train_selections.json` | `060ee51ba641640ecf8b113b0d68cf91e91a06a5c898f63372ad3797dcd84d72` | SENSITIVITY_PLAN.md | identical |
| `results/p2/bench_real/bench_c_real.json` | `8c44c795481031b1c9d623e9e423feeb8db356c2a33738e4ec18767822a167a3` | PREREG_28_FREEZE.md | exported copy; note strings in English; every key and value identical |
| `results/p2/channel_train.json` | `1b37ac3037927f05c7d7918b2775841e8d7bdf2302fcc258d5611ad904c24d1e` | PREREG_28_FREEZE.md | exported copy; note strings in English; every key and value identical |
| `results/p2/detector_recall_train.json` | `f7ae533bad515eb92edf1ff76d583534200ecfe78c028a826a4d5ecf62325076` | PREREG_28_FREEZE.md | exported copy; note strings in English; every key and value identical |
| `results/p2/prereg_cells.json` | `fb30790c2057755dfbc510e9001ef662a4ad3277b7934da2099a8fe41c8a087e` | PREREG_28_FREEZE.md | exported copy; note strings in English; every key and value identical |
| `results/p8b/deadlines_prior_uavdt.csv` | `f0c5d472745f7a7aef6d1f1441043b1f1a71c8a7f3db7cd23735747d4370057c` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/ego_visdrone.csv` | `0f2eebb27e66f3a0174ac18237e8263353df51844a84906049465f6b0cdf6ccc` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/ego_visdrone.json` | `c54b32f86d97a651ad316f58d7c1299da16a3142c9574329d498663fc25412fe` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0/egomotion_samples_visdrone_trainval.parquet` | `a509b92cac8b7c0efffa25061471d4bdc6b44cc33ceca80da888bfc944c364a4` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0/egomotion_seq_visdrone_trainval.parquet` | `7305e955ff58aab745aa2f536c40280b6287a95afaf04b98accc757c1a0feae7` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0/events_E0_visdrone.parquet` | `c2bd5832ad69a1a3403f7b262305b51c5bfc2e827626fb01c769bb492a3202f7` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0/events_E1_visdrone.parquet` | `61c25f2633d2e2691f225280dd4b4940091ba172b0a7ac7372bf3fd1e3efe354` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0/events_E2_visdrone.parquet` | `cfdb74ab09edc7b7ff42977271ca1043790fe968e87132c206fbdae41812a9b0` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0/events_E3_arrival_visdrone.parquet` | `406b1c1bce752cb5e48b83b5428515dd91bef206435d4f56eb3c18530f8e98ab` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0/events_E3_visdrone.parquet` | `dc8132ec0fdfc765def52003dadd32f228bfa75513b4ef8a98d2fbb7bd1d2bf2` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0/frames_visdrone.parquet` | `02f9a1b868ce7b8956dd3199902b3c3d50888ca981c15cd5ed88deb09dc9359d` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0/parse_visdrone.json` | `68789c2dafe7d0c87c50593e9718cd7fa3fb34097af8646e190d7faa5e8d063d` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0/rows_visdrone.parquet` | `6edcd91534c67cf5dd0a5a1c9cd2a3aae15e6c769ad94c8a68d3ba2566cadb37` | PREREG_28_v2_FREEZE.md | not distributed |
| `results/p8b/p0/tracks_visdrone.parquet` | `505c1d273489b479bbdcb07d3c59fccb7961a83f964f506593d78b18c1327ab4` | PREREG_28_v2_FREEZE.md | not distributed |
| `results/p8b/p0_strata_main_VEHICLE_p0.csv` | `25b06ce6496d1b266482d4b933e74fe09f208a5a812a827933666c841e3600d0` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0_strata_sens_4wheel.csv` | `084879eec7fe3abf19db5d2c99b1db3eb935c63e073ba5c4d28421f761e2b393` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/p0_visdrone.json` | `a6cbd8950a34c7dcae87903d1192966f77c0024998dc32e9082d754309dfaa3f` | PREREG_28_v2_FREEZE.md | exported copy; note strings in English; every key and value identical |
| `results/p8b/predictions_v2_stage1.csv` | `be099ea5b4279a7a7ee327e500d9d1de3f6136062e35dd6cac5ef04e205fa2b2` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/predictions_v2_stage1.json` | `c786a4b5e76384bcf271e8cd0f849544a8c96d2060e82ab47dd3dfce5b74129d` | PREREG_28_v2_FREEZE.md | identical |
| `results/p8b/predictions_v2_stage2.csv` | `30edbe14138fef643ef6066785f5d1e6e9831e33080dbb5aae7965458820e550` | PREREG_28_v2_STAGE2_FREEZE.md | identical |
| `results/p8b/predictions_v2_stage2.json` | `8c609602f4055ddd50153878e1d8ac13dd52d4527c15dd334d7f6128d285410a` | PREREG_28_v2_STAGE2_FREEZE.md | identical |
| `results/p8b/stage2/recall_params_visdrone_train.json` | `7bd3a8dbdd40df1514d9a21611f5f1bada33bc8afb1f3675a933706da173f03f` | PREREG_28_v2_STAGE2_FREEZE.md | identical |
| `results/p8b/stage2/timing_visdrone_train.json` | `c1cc083410338b1079bb69eee0761289c111f51fc89676e6cc4f75305c470962` | PREREG_28_v2_STAGE2_FREEZE.md | identical |
| `results/p8c/stage2/bench_c_visdrone_train.json` | `e4b08983f486b9d6fa6a1e2fca9dd0171d4cffefa1631c1dc2ec4e82a56f58d6` | PREREG_28_v2_STAGE2_FREEZE.md | identical |
| `results/p8c/stage2/configs_train.json` | `b39c133bb08d13b185c0cde11b550efecba49072989e01826454962e44adb158` | PREREG_28_v2_STAGE2_FREEZE.md, SENSITIVITY_PLAN.md | identical |
| `results/p8c/stage2/deadlines_visdrone_train.csv` | `95f487b7ff0576aa57960901080f4bfb59251a5777fe3aab909cb0233779c7c2` | PREREG_28_v2_STAGE2_FREEZE.md | identical |
| `results/p8c/stage2/meta_train_yolo26n_640.json` | `3bda12b1e73964c413532ac5abe4459eb7eafa30c53d785dfa34debf69701442` | PREREG_28_v2_STAGE2_FREEZE.md | identical |
| `results/p8c/stage2/meta_train_yolo26s_1024.json` | `d37c15f31d5b06bdc0e922b35aff71039bbb53fcb61bf2e85e7dbc2ce27120eb` | PREREG_28_v2_STAGE2_FREEZE.md | identical |
| `results/p8c/stage2/selections_train.json` | `5e60ec29909fdc5e427a1c1bb93add5bd1184312abc68ba84b64a2995566959d` | PREREG_28_v2_STAGE2_FREEZE.md, SENSITIVITY_PLAN.md | identical |
| `results/p8c/stage2/sigma_eff_train.csv` | `b6a2b0e4c368d8da138d724a40e2406441d4769c8f74df9bbec8ec6a6ccb9e59` | PREREG_28_v2_STAGE2_FREEZE.md | identical |
| `results/p8c/stage2/stage2_summary.json` | `75cea5416bf4736c67c9b8c6568692fc243754aebf39fc1b2fcf7498d2b5d0b2` | PREREG_28_v2_STAGE2_FREEZE.md, SENSITIVITY_PLAN.md | identical |
| `results/p8c/stage3/cells_test.csv` | `37cbbc7cc1ef148b30648176db15b96797952455f748198451eda014414a989b` | SENSITIVITY_PLAN.md | identical |

## Hash checks made optional

- `code/p3/p3_replay_test.py`, `code/p3/p3_score_report.py`: accept `results/p2/prereg_cells.json` when it is either the
  frozen original or the distributed copy (English notes; every key and value identical) and print which one was found.
- `code/p11/p11_sensitivity.py score`: without `results/p11/SENSITIVITY_PLAN.sha256` (not distributed) it prints that the
  plan check is skipped and that the scores are a re-run of a post hoc analysis.

## Export edits

Some exported files had absolute paths of the author's machines (replaced by `<repo>`, `<workspace>`, `$THS_DATASETS` and
`<home>`) or a journal name in a comment (removed). The sha256 of these files in the development repository:

| file | sha256 in the development repository |
|---|---|
| `DATA_SOURCES.md` | `94917219b44f474d38ab007fc085434f445e58d7e13333a13cd5c1ddd45fed18` |
| `code/paths.py` | `218eb6dbce3394aa66103decf42db986e3019136b1fe70b4e9f1e82cc533f5ee` |
| `results/p2/bench_openvino.json` | `12e4dc098d4fba2746709a0878f18496de655380873ff2e07f988c39a1b18994` |
| `results/p2/dump_queue_status.json` | `e28e88a52691d64ff830027dca43992b45911b55bff0fd1ac2869801e0f9ef18` |
| `results/p2/env_p2.json` | `815d3e4f54597b887cbc180091ae0ef0f52c60a6aef18f949909dc2befef5f0f` |
| `results/p2/uavdt_frames_verify.json` | `12c5ed619d2bd27648a8dac201f7beeb3f8261b7818f55e0e49eb88ca2979ee5` |
| `results/p2/verify_weights_v2.json` | `08624ede56c59628beac05c7d6b07deb402c88a98d2d2a42ce3816cc1ea0966f` |
| `results/p2/verify_yolo26n_visdrone_1024.json` | `4bf167db848e3ae83cff0ee33784168b1107ab1444b5e842319c286283930392` |
| `results/p2/verify_yolo26s_visdrone_1024.json` | `8663c5a7f0147631f2fc4385fa067352c861913d0521d654326eff9b90eba01f` |
| `results/p2/verify_yolo26s_visdrone_1024_nonms.json` | `c795bfba77a94dc7e5da7ee2f2d19444d3107d3002284c14d847c7a30f39fdfd` |
| `RESULTS_28_V2.md` | `7243d1ce708258b0c7753b6d386a930bd974c7a0580a378a94a354782448553d` |
| `code/p7/p7_lib.py` | `8a698e14ee3ff439d809d5313907e9a354c7caf3229b26d05be2c7b8326b9160` |
| `code/theory_checks.py` | `4ea102e2fb7386dbd44d6e4ca977b64ea67ec29ef4e75fe9be3635ab70e1c6dd` |
| `results/p8c/stage3_a3/scene_overlap.json` | `935f1a561a1125807af74ae27f1aecf71cc8f5e833c4d4f673e07c89d93a9f7f` |
| `code/p11/p11_sensitivity.py` | `95cba2ecb45dd9ac1e20212de5d9ac5300338f03528a02f055c4580d5272243b` |
| `code/p11/p11_numbers.py` | `0b2ce846aaa5254532037a44a0538b4dadfe57c50527053742a0487dd957e96a` |
| `code/p12/p12_make_schedules.py` | `f13d309dbede30e1261a040bbce59787326b4e2adf9f48f678aa15f7947812cb` |
| `code/p12/p12_energy_analyze.py` | `641c7f9f29138add92776c36d9acc5da827496eec995ab253a67f7fe4ff56a15` |
