# Noise Directory

This directory stores external noise files for multi-noise preprocessing.
The current layout uses the MS-SNSD noise split:

```text
Noise/
  train/
    *.wav
  test/
    *.wav
```

Current source:

- Dataset: Microsoft Scalable Noisy Speech Dataset (MS-SNSD)
- Local clone: `external_datasets/MS-SNSD`
- Training noise source: `external_datasets/MS-SNSD/noise_train`
- Test noise source: `external_datasets/MS-SNSD/noise_test`

Current local split:

- `Noise/train`: 128 wav files
- `Noise/test`: 51 wav files

Audio files under this directory are ignored by Git. Keep only lightweight notes
and placeholders in the repository.

Example command:

```powershell
$env:PYTHONPATH='src'
python -m avdcnn.prepare_tmsv --data-root Data --output-dir generated_mssnsd_sp01 --speakers SP01 --noise-dir Noise/train --snr-db 5 0 -5 --mouth-crop auto --overwrite
```

If `--noise-dir` is omitted, preprocessing falls back to the original white-noise
mixing behavior.

For a fair generalization test, train with `Noise/train` and generate/evaluate a
separate test set with `Noise/test`.
