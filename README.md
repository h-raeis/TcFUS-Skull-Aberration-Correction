# Deep Learning-Guided Skull-Induced Phase Aberration Correction in Transcranial Focused Ultrasound

This repository accompanies a simulation study of transcranial focused ultrasound. A cross-attention network combines ultrasound transmission waveforms with a CT-derived skull mask to estimate a two-dimensional skull sound speed map. Virtual-source simulations use this map to calculate phase aberration correction delays.

The repository includes the trained network, temporal inputs for all 119 held-out slices from 21 subjects, scripts for training and focusing, and archived measurements. CT images, skull masks, reference sound speed maps, and the full training dataset are excluded. The examples support inference with locally reconstructed masks. Training and the full MATLAB focusing pipeline require additional prepared data.

## Explore the transmission data

Use Python 3.11. From the repository root in Windows PowerShell, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples/demo.py
```

The [demo](examples/demo.py) loads sample 201 from Figure 4 and reports the number of valid paths. For this sample, it also reads the archived focal maps and reports the normalized target pressures. This step does not run inference. Use `--sample 109`, for example, to inspect another sample.

The [complete sample table](metadata/temporal_samples.csv) links each temporal file to its CQ500 subject, series folder, DICOM filename, and source slice. Slice indices start at 1 after sorting the series by ascending position along the DICOM slice normal. The scan position is in millimeters. The checksum identifies the expected binary mask. For CQ500CT263, the thin series spans two archive parts.

| Sample | CQ500 ID | Series folder | DICOM file | Slice index |
| --- | --- | --- | --- | ---: |
| [109](examples/temporal/rf_sample_0109.npz) | CQ500CT25 | CT Thin Plain | CT000168.dcm | 129 |
| [201](examples/temporal/rf_sample_0201.npz) | CQ500CT45 | CT PRE CONTRAST THIN | CT000128.dcm | 112 |
| [1065](examples/temporal/rf_sample_1065.npz) | CQ500CT263 | CT PLAIN THIN | CT000168.dcm | 119 |

Each [temporal file](examples/temporal/) contains normalized RF amplitude, a lossless encoding of the water-referenced time channel, normalized transmitter and receiver coordinates, and path validity flags. The `load_temporal` function in the demo restores the waveform tensor in transmitter, receiver, channel, and time order (128 x 11 x 2 x 1,626).

## Reconstruct a skull sound speed map

Obtain the corresponding CT slice from [CQ500](https://headctstudy.qure.ai/dataset) under its original terms. For sample 201, select CQ500CT45, series CT PRE CONTRAST THIN, file CT000128.dcm. Keep the DICOM files outside the repository.

From the repository root in MATLAB R2024b with Image Processing Toolbox, run the following commands and select the matching DICOM file:

```matlab
addpath('examples')
[name, folder] = uigetfile('*.dcm');
if ~isequal(name, 0)
    prepare_mask(201, fullfile(folder, name));
end
```

The [mask preparation script](examples/prepare_mask.m) segments the selected slice, resamples it onto the simulation grid, removes water-filled cavities, and verifies the mask checksum before saving it locally. Run CPU inference in PowerShell:

```powershell
.\.venv\Scripts\python.exe examples/demo.py --sample 201 --mask data/masks/mask_0201.mat
```

The predicted 920 x 920 map is saved to `data/predictions/ss_0201.npy` in m/s with NaN outside bone. The input CT and the reference sound speed map are not required by the network once the mask is prepared. To use another sample, change the sample ID in both commands and use its corresponding DICOM file and mask. Local masks and predictions are excluded from Git by the `data/` rule.

[Element delays](examples/phase_correction.mat) and [focal pressure envelopes](examples/focal_maps.npz) are provided for sample 201 only. The stored condition order is GT, NN, Water, Homogeneous. The demo displays Homogeneous before Water to match the manuscript.

### Data provenance

The simulations used skull models derived from the CQ500 dataset by Qure.ai and CARING ([Chilamkurthy et al., 2018](https://doi.org/10.1016/S0140-6736(18)31645-3)). Processing involved skull segmentation, resampling, acoustic property conversion, simulated transmission, and waveform preprocessing.

## Reproduce the reported summaries

From the repository root, run the following commands in Windows PowerShell with Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pandas==2.3.3
.\.venv\Scripts\python.exe summarize_results.py
```

The [archived measurements](focusing/intracranial_results/) cover 119 test slices from 21 subjects. The script reports reconstruction errors and focusing performance across slices. For each focusing condition, it first averages available intracranial targets within each slice. Missing focal areas and overlap values indicate clipping at the evaluation window.

Target indices 1 through 5 correspond to (0, 0), (0, 25), (0, 50), (25, 0), and (50, 0) mm. The CSV labels GT, NN, Homogeneous, and Water denote ground-truth correction, deep learning-based correction, homogeneous skull correction, and uncorrected focusing. Target pressure is stored as a fraction of the ground-truth-corrected pressure and peak-to-target distance in meters.

## Evaluate or train the network

[Supplementary Table S2](metadata/Table_S2_CQ500_subject_partitions.csv) gives the CQ500 subject assignments. The [sample index](model/reference_run/manifest.csv) links each prepared file to its subject and partition. Training, validation, and testing used 921, 112, and 119 slices, respectively.

The full workflow requires prepared radiofrequency (RF) samples with masks and reference maps. The temporal NPZ files alone cannot be used as training MAT files. Place the separately obtained `rf_sample_NNNN.mat` files in `data/rf/`. Install the [dependencies](requirements.txt) and run the [evaluation script](model/reference_run/code/evaluate.py) to evaluate the included [checkpoint](model/reference_run/best.pt) on the validation set.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe model/reference_run/code/evaluate.py
```

For CPU evaluation, set `$env:CUDA_VISIBLE_DEVICES = "-1"` before running Python. For held-out testing, set `EVALUATION_SPLIT = 'test'` and `ALLOW_FINAL_TEST = True` in `evaluate.py`. Use `samples.csv` for slice-level comparisons. The validation summary weights subjects equally.

To retrain, run `.\.venv\Scripts\python.exe model/reference_run/code/train.py`. The study used PyTorch 2.7.1, seed 42 for initialization and training order, and seed 43 for the validation loader. The original run completed 50 epochs of a configured maximum of 100. The release script caps training at 50 epochs. Epoch 47 yielded the lowest validation mean absolute error (99.52 m/s).

## Simulate focusing

Use MATLAB R2024b with k-Wave and its CUDA solver on the MATLAB path, Image Processing Toolbox, and Signal Processing Toolbox. Place the corresponding prepared `sdata_NNNN.mat` acoustic maps in `data/acoustic_maps/`. From the repository root in MATLAB, run:

```matlab
setenv('TCFUS_PYTHON', fullfile(pwd, '.venv', 'Scripts', 'python.exe'))
addpath('focusing')
run_focusing_test_batch
update_homogeneous_focusing_jobs
```

The second stage adds the homogeneous skull comparison at 2,400 m/s. Run the following command in PowerShell to retain intracranial targets and write the filtered table to `focusing/recomputed/`.

```powershell
.\.venv\Scripts\python.exe focusing/intracranial_results/audit_intracranial_targets.py
```
