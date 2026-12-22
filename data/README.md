# Data

No videos, features or model weights are stored in this repository. Everything under
`data/` except this file is git-ignored.

## Expected layout

```text
data/
├── raw/
│   ├── violence/
│   │   ├── clip_0001.mp4
│   │   └── camera_07/            # optional: one sub-folder per source recording
│   │       ├── segment_01.mp4
│   │       └── segment_02.mp4
│   └── non_violence/
│       ├── clip_0002.avi
│       └── camera_07/
│           └── segment_03.mp4
├── manifest.csv                  # written by `vdetect manifest`
└── features/                     # written by `vdetect extract-features` (one .npy per clip)
```

- The two class folder names are fixed: `violence` (label `1`) and `non_violence` (label `0`).
- Supported extensions: `.mp4`, `.avi`, `.mov`, `.mkv` (configurable in `configs/default.yaml`).
- Paths can be changed in the config (`paths.raw_dir`, `paths.manifest`, `paths.features_dir`).

## Groups and leakage

Clips cut from the same source recording are near-duplicates. If they land in both the
training and test split, test metrics are inflated. The manifest therefore assigns every
clip a `group_id`, and the split is made **per group**:

1. A clip inside a sub-folder of a class folder (e.g. `violence/camera_07/segment_01.mp4`)
   gets the sub-folder name as its group. The same sub-folder name under both class folders
   is treated as the same source.
2. Otherwise, if `data.group_regex` is set, its named group `group` is matched against the
   file stem (e.g. `^(?P<group>[a-z]+\d+)_` for files like `cam12_0004.mp4`).
3. Otherwise the clip is its own group.

## Sourcing data

Use only footage you have the right to process: public research datasets used under their
license terms, or recordings collected with the informed consent of the people shown.
Check that redistribution of derived artifacts (features, weights) is permitted before
sharing them.

The original notebook (`notebooks/01_original_training.ipynb`) was trained on a flat
folder of `.avi` clips whose file names start with `fi` (fight) or `no` (no fight). To use
data in that convention, move `fi*` files into `raw/violence/` and `no*` files into
`raw/non_violence/`.
