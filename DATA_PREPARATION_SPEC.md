# Data Preparation Spec

## Goal

Build a compact AVA-256-derived still-image dataset for VGGT fine-tuning that matches the target deployment setup.

## Requirements

- use one fixed set of 6 decoder cameras for all subjects
- use additional non-input cameras as held-out supervision views
- sample frames sparsely to cover pose and expression diversity
- crop images to square, head-centered views
- resize all processed images to `518 x 518`
- keep subject-disjoint `train`, `val`, and `test` splits

## Functionality

The pipeline should:

1. download only required metadata and the chosen 6 camera streams
2. retain other valid cameras as a pool for held-out target-view sampling
3. create subject split manifests
4. select a small set of diverse frames per subject
5. preprocess selected images into square `518 x 518` outputs
6. write manifests mapping subjects, frames, cameras, and processed files

## Defaults

- splits: `216 train / 20 val / 20 test`
- frame count: `32-128` selected frames per subject
- inputs: fixed 6-camera ring chosen to approximate the real rig
- targets: random sample from valid non-input cameras for each subject/frame
- crop source: segmentation or projected geometry when available

## Outputs

- subject manifest
- split manifest
- 6-camera input manifest
- selected-frame manifest
- processed image index

## Open Questions

1. Which 6 AVA camera IDs should define the canonical ring?
2. Is segmentation required for phase 1 cropping?
3. How many frames per subject should the first build keep?
4. What output format should processed images use?
