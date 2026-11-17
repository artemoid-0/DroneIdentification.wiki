# Data sources and rebuild

*Written 2026-11-17, when the project's local data (118 GiB on an old external drive) was checked file by file before it was deleted. All of it is public or can be generated again with this repository; this page says where from and how. Everything below was checked against the original files while they still existed.*

## What the local data was

| Folder | Size | What | Now |
|---|---|---|---|
| `SIGNALS/` | 49.3 GiB | RFUAV raw recordings, one RAR archive per transmitter | Hugging Face, below |
| `SAVE_PATH/MANY_NOISES/` | 21.9 GiB | this project's spectrograms: 89,442 JPGs, made on Windows in July 2025; the dataset of the runs in `training_output/` | generated again with `NoiseAdding`, below |
| `ValidationSet_5Drones/` | 45.9 GiB | two of RFUAV's own validation archives (`DJI AVTA2.rar`, `DJMAVIC3PRO.rar`); not used by this code | Hugging Face |
| `dataset_log_2025-07-26_04-14-32.txt` | 193 KiB | a train/val/test split written by an earlier version of the data loader, from a test on the FLYSKY FS I6X frames | `training_output/` in the repository |

## Source: RFUAV on Hugging Face

[kitofrank/RFUAV](https://huggingface.co/datasets/kitofrank/RFUAV), Apache-2.0. Paper: R. Shi et al., *RFUAV: A Benchmark Dataset for Unmanned Aerial Vehicle Detection and Identification*, [arXiv:2503.09033](https://arxiv.org/abs/2503.09033).

Each transmitter is one RAR5 archive of 1-second recordings, `<transmitter>/[<band>/]packN_A-Bs.iq` (interleaved float32 I/Q at 100 MS/s, 800 MB per full second), with an `.xml` of capture settings. Download from `https://huggingface.co/datasets/kitofrank/RFUAV/resolve/main/<archive>` (spaces as `%20`), check it with `sha256sum`, and unpack with any RAR5 tool: `7z x`, `unrar x` or `bsdtar -xf`.

| Archive | Bytes | SHA-256 | Used for the dataset |
|---|---|---|---|
| `DAUTEL EVO NANO.rar` | 3,365,041,319 | `47935fca02b03e772e3f324fc468ba4614fb800791209c13654d24bcf5636d9e` | all 13 recordings |
| `DEVENTION DEVO.rar` | 1,533,575,359 | `02c6a1463d3a7b7179d9233bf950a5c7e27faf12ac0f3fedd4c56bbd0c680e7f` | all 6 |
| `DJI AVATA2.rar` | 11,409,316,020 | `c0fea8f6d10af00a8c2c1442baa63db25e74e5a2cc802b79dc2dc337138fbe67` | all 44, bands `VTSBW=10`, `20`, `40`, `60` |
| `DJI FPV COMBO.rar` | 14,998,447,951 | `dbe87d15c1bf4693621e602dae41f55138e3f07cb097bf7c2b45496fa5c6d793` | `VTSBW=40`: all 10; `VTSBW=20`: 8 of 15 (`pack3_2-3s` … `pack3_9-10s`); `VTSBW=10`: none |
| `DJI MAVIC3 PRO.rar` | 5,159,757,084 | `86f62f13bf9f5ddb3ebca64cc745980cd5dc3f79635e636d96e29d8ccf049dad` | all 18 |
| `DJI MINI3.rar` | 6,484,836,469 | `b0a242e8401d403ae47fd152af577abc70fb5ee22c85d068c9cd6d574d5ae3e7` | all 17 |
| `DJI MINI4 PRO.rar` | 4,945,879,172 | `1f6162c2b1103b80151189724d81764987c688a59c4ab472f3547c9276ac5771` | all 14 |
| `FLYSKY EL 18.rar` | 1,844,761,951 | `70251f5f3d46d28a210080e25d70eec93442012c7dcfee5e19102b7e8e8e4254` | all 7 |
| `FLYSKY FS I6X.rar` | 1,570,515,514 | `48485e194017cecc28e75d2457e6c1023489c01b2c88ba331b0e74710204fe46` | all 6 |
| `FLYSKY NV 14.rar` | 1,638,149,540 | `7eab4e384cc8411fb66962c920159865a744920c3f7045af5e8fb03cde0ce771` | none (downloaded, not used) |
| `ValidationSet_5Drones/DJI AVTA2.rar` | 13,606,434,115 | `586eaf2ac520ed6696b5ab9aceac73b5e082f001ccc2b8a9921b9fda806a0db0` | not used by this code |
| `ValidationSet_5Drones/DJMAVIC3PRO.rar` | 35,650,995,510 | `7d9a62b05060b1273c2fb9f7c231e4211b8e950c3fda58169b9b90de9fbb1b9e` | not used by this code |

The local copies of these archives were byte-identical to these files (except two copies damaged on the drive, of `DAUTEL EVO NANO.rar` and `DEVENTION DEVO.rar`).

## Generating the spectrograms

1. Python 3.12 with `NoiseAdding/requirements.txt`. matplotlib must stay below 3.10 (see below). `NoiseAdding/noise/gpu.py` imports `torch` even when running on the CPU, so PyTorch has to be installed; the CPU build is enough: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
2. For each transmitter, set in `NoiseAdding/main.py` `DATA_PATH` to its unpacked folder and `SAVE_PATH` to `SAVE_PATH/MANY_NOISES/<transmitter>`, then run `python -m NoiseAdding.main` from the repository root. Bands become subfolders (`VTSBW=10` …), or `default_band` when there are none.
3. Each recording gives 10 frames per full second (`packN_A-Bs_frame_0000.jpg` …, 1200×1200): in `original/`, and in 63 noise folders, `AWGN_SNR_±XXdB` for −20…+20 dB and `AWGN_Local_±XXdB_winW` for the same levels with windows 64…2048.

`ClassificationModel/main.py` then reads `SAVE_PATH/MANY_NOISES` as before.

## How close a rebuild gets

Tested 2026-11-17 by unpacking recordings from the archives above and running `CPUProcessor`:
- **Clean frames** (`original/`): with matplotlib 3.9.4 (3.8.4 and 3.7.5 alike), 10 of 20 frames tested were byte-identical to the originals; the others differ in at most 0.1 % of pixels by at most 13 of 255 levels, floating-point rounding as the originals were made on Windows. From matplotlib 3.10 on, images are resampled differently: about 5 levels off on average, visibly the same.
- **Noise folders:** `noise/profiles.py` draws the noise without a seed, so every run gives new images, and as the `hsv` colours are scaled to each image's extremes, a new draw shifts the whole palette. The noisy frames behind `run_001`…`run_005` are gone; regenerated ones are equivalent, not identical. Seeding `np.random` per recording would make future runs repeatable.

## The original dataset

| Transmitter | Band | Clean frames | Notes |
|---|---|---|---|
| DAUTEL EVO NANO | `default_band` | 120 | `AWGN_Local_+00dB_win1024` missing; `AWGN_Local_+00dB_win128`: 18 of 120 frames |
| DEVENTION DEVO | `default_band` | 60 | |
| DJI AVATA2 | `VTSBW=10` / `20` / `40` / `60` | 92 / 90 / 126 / 115 | |
| DJI FPV COMBO | `VTSBW=20` / `40` | 80 / 100 | `VTSBW=20`: 8 of its 15 recordings |
| DJI MAVIC3 PRO | `VTSBW=10` / `20` | 88 / 90 | |
| DJI MINI3 | `VTSBW=10` / `20` | 90 / 80 | |
| DJI MINI4 PRO | `VTSBW=10` / `20` | 70 / 70 | |
| FLYSKY EL 18 | `default_band` | 70 | |
| FLYSKY FS I6X | `default_band` | 60 | |

Every set had its clean frames and all 63 noise folders with the same number of frames, except as noted: 1,401 clean and 88,041 noisy frames, 89,442 in all.
