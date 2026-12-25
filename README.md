# FineGuard

Reference implementation of *Sensor-Based Fine-Grained Age-Group Identification via Age-Progression-Aware Learning for Child Protection*.

FineGuard estimates age groups from smartphone motion sensor data.

## Quick start

Run from the repository root on CPU or CUDA.

```bash
python3 -m pip install -r requirements.txt
python3 test.py
```

[test.py](test.py) reads one CSV per participant and prints the true age group, prediction and result. Inference runs offline using the [trained weights and cached TableGPT features](weights/).

We selected [20 de-identified examples](data/), five per age group, to illustrate both correct and incorrect predictions.

| CSV label `y` | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Age group | 3–7 | 8–12 | 13–17 | 18+ |

## Training

Run `python3 fineguard.py` to try both training stages on synthetic data.

<details>
<summary>Train on your own data</summary>

Follow the [sample CSV format](data/user_01.csv) and split participants into separate training and test folders. Both splits must cover all four age groups. Use new output directories.

```bash
python3 preprocess.py ../sensors/train ../paired/train
python3 preprocess.py ../sensors/test ../paired/test
python3 fineguard.py --data ../paired
```

To include semantic features, install `transformers` and add `--tablegpt /path/to/TableGPT2-7B` to both preprocessing commands.

</details>
