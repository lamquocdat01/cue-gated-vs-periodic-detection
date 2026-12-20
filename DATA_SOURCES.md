# DATA_SOURCES

No dataset file (frames, annotations, zips) is redistributed in this repository. Download UAVDT and VisDrone from their official
sources, accept their terms, and set the environment variable `THS_DATASETS` to the parent folder (layout in `code/paths.py`).
The sha256 values below are those of the original zip files used for the paper; check your download against them.

Layout under `$THS_DATASETS`: UAVDT annotations `UAVDT/annotations/`, frames `UAVDT/frames/UAV-benchmark-M/`;
VisDrone2019-VID `VisDrone2019-VID/{train,val,test-dev}/` (folders `VisDrone2019-VID-<split>` renamed to `<split>`);
VisDrone2019-DET-train `VisDrone2019-DET/VisDrone2019-DET-train/`.

## UAVDT (first pre-registration, `PREREG_28.md`)

Official page: https://sites.google.com/view/grli-uavdt (Google Drive links below). Terms: research purpose only (dataset README);
toolkit under GNU GPL.

| file | content | URL | bytes | sha256 |
|---|---|---|---|---|
| UAVDT_MOT_toolkit.zip | UAV-benchmark-MOTD_v1.0 (ground truth + toolkit) | https://drive.google.com/open?id=19498uJd7T9w4quwnQEy62nibt3uyT9pq | 245719325 | `1e565da8c2a035bf1e56b1322de76c74b73702ea3b0f918f45debf69c2b26799` |
| UAVDT_attributes.zip | sequence attributes (M_attr) | https://drive.google.com/open?id=1qjipvuk3XE3qU3udluQRRcYuiKzhMXB1 | 9503 | `ac6f85e355db3f4808cd64148b1f3c33933906ebd47c63939bb7eba6974824d1` |
| UAV-benchmark-M.zip | frames UAV-benchmark-M | https://drive.google.com/file/d/1m8KA6oPIRK_Iwt9TYFquC87vBc_8wRVc/view | 6790452113 | `e82675c938e4e6bd65b4533dba2fb6a028e3e60bd3577cc2f3031504bd585b08` (see `results/p2/uavdt_frames_verify.json`) |

Counts: 50 sequences (train 30 / test 20), 40 421 frames, frame size 1024×540 or 960×540 (the paper of the dataset states 1080×540),
2 653 vehicle tracks, 798 795 boxes (car 755 688, truck 25 086, bus 18 021). Parsing notes: `*_gt_whole.txt` is used (format as in
the README: out_of_view ∈ {1,2,3}, occlusion ∈ {1,2,3,4}, category ∈ {1,2,3}); in `*_gt.txt` columns 8/9 are constant; the test
attribute file `M0701 _attr.txt` contains a space in its name (stripped by the parser).

## VisDrone2019-VID (second pre-registration, `PREREG_28_v2.md`)

Official source: https://github.com/VisDrone/VisDrone-Dataset (Google Drive links below). Terms: VisDrone / AISKYEYE terms
(academic, non-commercial research only). Downloaded 2026-12-12.

| file | URL | bytes | sha256 | sequences | frames |
|---|---|---|---|---|---|
| VisDrone2019-VID-train.zip | https://drive.google.com/file/d/1NSNapZQHar22OYzQYuXCugA3QlMndzvw/view | 8080572990 | `3d7ddd2216524c5a12dcb55cee5bedf99f4625f7093bbf446072f40b8d9c1ea6` | 56 | 24 201 |
| VisDrone2019-VID-val.zip | https://drive.google.com/file/d/1xuG7Z3IhVfGGKMe3Yj6RnrFHqo_d2a1B/view | 1602397759 | `0e1b44481ad701cec088089ab9630b957b2bf247a759c62eba1bec9a887d3865` | 7 | 2 846 |
| VisDrone2019-VID-test-dev.zip | https://drive.google.com/open?id=1-BEq--FcjshTF1UwUabby_LHhYj41os5 | 2293482321 | `5026e6b7565557d9479d890f20a8e34b9c936a80fa8075f345f3df2c8ef6e64a` | 17 | 6 635 |

Total 80 sequences / 33 682 frames (33 679 with annotations). The train counts match the official toolkit README. Parse summary:
`results/p8b/p0/parse_visdrone.json`.

## VisDrone2019-DET (detector training; A3 scene-overlap check)

The detectors (YOLO26-s/-n) were trained on VisDrone2019-DET (notebooks in `code/kaggle/`). The training copy is the zip that the
pinned ultralytics 8.4.163 downloads from `VisDrone.yaml`:

| file | URL | bytes | sha256 |
|---|---|---|---|
| VisDrone2019-DET-train.zip | https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip | 1549875511 | `86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84` |

6 471 images; the sha256 equals the one in the training manifest of the weights. Used by `code/p8c/p8c_scene_overlap.py`
(A3, `results/p8c/stage3_a3/scene_overlap.json`). The val and test-dev parts of VisDrone2019-DET are available from the official
source above.
