# VGGT Fine-Tuning Spec for 3D Head Gaussian Splat Reconstruction

## Objective

Fine-tune a VGGT-based model to reconstruct a 3D head as a set of Gaussian splats from sparse multi-view observations.

For each training sample:

- use 6 calibrated AVA-256 decoder views as conditioning inputs
- predict Gaussian splat parameters for the head
- render the predicted splat into held-out views from the same frame
- optimize a rendering loss against the held-out ground-truth images

Generalization will be measured on held-out subjects, so all dataset splits must be identity-disjoint.

## Dataset

Primary dataset: AVA-256 decoder captures.

Required per-frame assets:

- RGB images for all available decoder cameras
- camera intrinsics and extrinsics
- frame list metadata

Optional auxiliary assets for later phases:

- segmentation masks for foreground or face-focused rendering losses
- registered meshes
- 3D keypoints

The initial milestone should use only decoder-side multiview data. The headset encoder stream is not required for the first training system.

## Sample Definition

The training unit is a `(subject, frame)` pair.

For each sample:

1. Load all valid camera views for a chosen frame.
2. Select 6 input views.
3. Select `K` target views from the remaining cameras for novel-view supervision.
4. Feed the 6 input views and camera parameters to the model.
5. Predict a fixed-size set of Gaussian splat parameters.
6. Render the splats into each target view.
7. Compute losses against the target-view images.

Camera sampling should avoid repeatedly choosing only near-frontal views. The selection logic should encourage angular coverage around the head.

## Split Strategy

Splits must be performed at the subject level.

Recommended default split:

- 216 train subjects
- 20 validation subjects
- 20 test subjects

Rules:

- no subject may appear in more than one split
- validation is used for model selection and ablations
- test is held untouched until the protocol is stable

Artifacts to create:

- a subject manifest listing all AVA-256 identities
- explicit train, validation, and test subject lists committed to the repo

## Model Formulation

### Inputs

- 6 RGB images from the same frame
- corresponding camera intrinsics
- corresponding camera extrinsics

### Backbone

Use VGGT as the multi-view conditioning backbone. The backbone choice still needs to be pinned down to a specific implementation and checkpoint.

### Output Representation

The model predicts a fixed-budget set of Gaussians representing the visible head.

Each Gaussian should minimally include:

- 3D center
- scale or covariance parameterization
- rotation
- opacity
- color or appearance features

The first version should use a fixed number of Gaussians per sample rather than dynamic growth or pruning.

## Rendering Supervision

The predicted Gaussian set is differentiably rendered into the held-out target cameras.

Initial supervision:

- RGB reconstruction loss: `L1` or Charbonnier
- perceptual or structure term: `SSIM` or `LPIPS`
- Gaussian regularization on opacity and scale

Recommended additions after the first stable run:

- foreground-masked loss using segmentation
- silhouette loss
- auxiliary geometry consistency losses if mesh- or keypoint-based supervision is introduced

## Training System

Target hardware:

- 1 node
- 8 x RTX 3090 GPUs
- PyTorch distributed training

Recommended training setup:

- PyTorch DDP with one process per GPU
- mixed precision
- gradient clipping
- gradient accumulation if needed
- per-GPU batch size in the 1 to 2 range initially

Practical constraints:

- memory pressure will be dominated by 6 input images, the VGGT backbone, Gaussian parameter decoding, and multi-view rendering
- full-resolution supervision is unlikely to be the correct starting point on 3090s
- begin at reduced image resolution and scale up after throughput and stability are verified

## Data Loader Requirements

The current AVA-256 code in this repo is built around single-camera samples for an autoencoder. A new loader or wrapper is needed for this project.

Required loader behavior:

- sample by subject and frame, not by single camera image
- gather all usable views for that frame
- produce 6 input views plus `K` target views
- expose camera matrices in a renderer-friendly format
- skip missing or corrupt frames without breaking the batch
- optionally return segmentation masks

## Evaluation

Primary metrics:

- PSNR on held-out target views
- SSIM on held-out target views
- LPIPS on held-out target views

Evaluation slices:

- validation identities
- test identities
- view-angle buckets if camera geometry makes that practical

Qualitative outputs:

- input-view mosaics
- predicted novel-view renders
- turntable or sweep visualizations of predicted splats

## Risks

Main technical risks:

- unstable early training when Gaussian parameters are unconstrained
- memory bottlenecks on 24 GB GPUs
- weak generalization if the 6 input views lack angular diversity
- background leakage if losses are applied on the full image too early

Mitigations:

- keep the first representation simple
- use conservative Gaussian regularization
- start with masked losses if background dominates
- cap target-view count `K` for throughput

## Recommended Initial Decisions

These are the defaults to use unless later experiments show otherwise:

- dataset: AVA-256 decoder data
- split: 216 train / 20 validation / 20 test
- conditioning views: 6
- target views per sample: `K = 4` initially
- representation: fixed-count Gaussian splats
- supervision: RGB reconstruction + regularization
- runtime: PyTorch DDP on 8 x RTX 3090 with mixed precision

## Open Decisions

The following items still need to be specified before implementation is complete:

1. Exact VGGT implementation and pretrained checkpoint.
2. Whether the backbone is fully fine-tuned or partially frozen.
3. Initial image resolution for training.
4. Initial Gaussian count budget.
5. Whether segmentation masks are included in the first milestone.
6. Whether auxiliary losses from meshes or keypoints are in scope for phase one.

## Implementation Roadmap

### Phase 1: Dataset and Protocol

- create subject split manifests
- implement `(subject, frame)` sampling
- implement 6-input / `K`-target camera selection
- validate calibration and image loading

### Phase 2: Model and Renderer

- integrate or import the chosen VGGT backbone
- add Gaussian parameter prediction heads
- integrate differentiable Gaussian rendering

### Phase 3: Training Loop

- build DDP training entrypoint
- add mixed precision and checkpointing
- add validation rendering and scalar logging

### Phase 4: Stabilization

- tune target-view count, Gaussian budget, and image resolution
- add masking and regularization refinements
- inspect qualitative failures

### Phase 5: Final Evaluation

- lock protocol
- train selected configuration
- report metrics on held-out test subjects

## Immediate Next Step

The next implementation milestone should be the data protocol:

- define subject-level train, validation, and test splits
- implement a new AVA-256 multi-view dataset that emits 6 conditioning views and held-out render targets per frame

That work is the minimum needed before model integration can proceed cleanly.
