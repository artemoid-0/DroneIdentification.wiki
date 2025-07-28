# 📘 Introduction
This project is dedicated to the task of classifying unmanned aerial vehicles (drones) based on their radio-frequency signals. We create a synthetic dataset with various types of noise and SNR levels, convert the signals into spectrograms, and train a machine learning model capable of distinguishing drones even in the presence of strong interference. The project consists of two main parts: 
1. **Generation of distorted signals and spectrograms**: We synthesize multiple noise variants, add them to the original signals, and save the results as spectrograms. 
2. **Data processing and classifier training**: We prepare datasets, apply transformations, train the model, validate and test it under different noise levels. 

⚠️ **Sources**: The data used in this project is based on pre-collected signals from another project. The processing algorithm and pipeline structure are inspired by the methodology presented in the paper: 
[RFUAV: A Benchmark Dataset for Unmanned Aerial Vehicle Detection and Identification](https://arxiv.org/pdf/2503.09033) 
[GitHub repository of the authors](https://github.com/kitoweeknd/RFUAV). 
The project is initially focused on realism, scalability, and flexibility in experiment configuration. The code is easily adaptable to new noise types, frequencies, formats, or model architectures. 

# 1. Generation of Distorted Signals and Spectrograms 
## 1.1 Source Data 
The input data for the project are drone radio signals recorded in the `.iq` format (In-phase and Quadrature components). Each record represents a fragment of a complex radio signal captured using an SDR receiver with a **100 MHz** sampling rate. 

**🗂 Example file:** 
`DJI MINI4 PRO/VTSBW=10/pack1_0-1s.iq` 
**📈 Duration:** 1 second 
**🔢 Type:** float32, alternating I and Q values 
**📡 Sampling rate:** 100 MHz 

### 🔍 Visualization of the IQ Signal 
Before generating spectrograms, it's useful to inspect the signal structure in two representations: 

#### ✅ Time domain 
We plot the first 1000 samples for the I and Q components to evaluate the signal dynamics. 

📉 *Example plot:* 
![iq_time_plot](https://github.com/user-attachments/assets/258bd5ea-e8c7-4e61-a791-95d839192433) 

#### ✅ Frequency domain (amplitude spectrum) 
Using FFT, we plot the signal's spectrum, showing the distribution of energy across frequencies. 

📉 *Example spectrum:* 
![iq_freq_plot](https://github.com/user-attachments/assets/f3195c59-4b39-4905-85d4-8174dd220f18) 

--- 

## 1.2 Spectrogram Construction of the Original Signal 
At this stage, we convert the complex radio signals in `.iq` format into visual spectrograms. These images are used as input for the classification task. Spectrograms provide a clear representation of the time-frequency characteristics of the signal, which is especially useful when analyzing the impact of various noises. The input `.iq` files contain complex samples of the radio signal recorded at a fixed sampling rate (in our case, **100 MHz**). Each sample consists of two real values: I (in-phase) and Q (quadrature). These values are used to form a complex number array:

```python
complex_signal = I + jQ
```

### ⚙️ Spectrogram Construction Algorithm

1. **Segmentation**  
   To achieve time resolution, the signal is divided into short segments of fixed duration (e.g., 0.1 seconds). Thus, multiple spectrograms are generated from a single file. This creates a "video sequence" showing the signal's evolution over time.

2. **STFT transformation**  
   For each segment, a short-time Fourier transform (STFT) is applied to evaluate the energy distribution across frequencies at each time interval. We use `scipy.signal.stft` with the following parameters:  
   - `nperseg = 1024` (window size)  
   - Hamming window (`hamming`)  
   - `return_onesided=False` — since we work with complex signals, we retain full information.

3. **FFT shift**  
   After computing the STFT, the result is shifted using `np.fft.fftshift`, so that the zero frequency appears at the center of the spectrum. This makes the image symmetric with respect to the center of the frequency axis.

4. **Convert to dB**  
   The magnitude of the complex spectrum is converted to a logarithmic scale (dB), making weak components of the signal more visible:  
   `spectrum_db = 10 * log10(|Zxx| + ε)`  
   Here, `ε = 1e-12` is used to prevent taking the logarithm of zero.

5. **Visualization and saving**  
   The resulting spectrogram image is saved in `.jpg` format without axes and margins. The `hsv` colormap is used, as it effectively visualizes differences in frequency composition.

---

### 🖼 Example Visualization

![pack1_0-1s_frame_0000](https://github.com/user-attachments/assets/ed0451d9-2676-4c37-b6fb-14521500506a)

---

### 📁 Output File Structure

Each `.iq` file after processing is saved in the `original/` folder, with the directory structure (e.g., by frequency bands) preserved.

Inside the folder, spectrograms are created with filenames like:  
- `pack1_0-1s_frame_0000.jpg`  
- `pack1_0-1s_frame_0001.jpg`  
- ...

**Example:**

```markdown
MANY_NOISES/
└── DJI MAVIC3 PRO/
    └── original/
        └── VTSBW=10/
            ├── pack1_0-1s_frame_0000.jpg
            ├── pack1_0-1s_frame_0001.jpg
            └── ...
```

### 🧩 Where the logic is implemented in the code
The call to process the original signal is located in the `process_single_iq` method of the `RFUAVPipeline` class:

```python
self.processor.generate_spectrogram(complex_signal, original_dir, base_name)
```

The `generate_spectrogram` function itself is implemented in the `CPUProcessor` class and contains the logic for STFT, logarithmic conversion, visualization, and saving:

```python
f, t, Zxx = stft(...)
Zxx = fftshift(...)
spectrum_db = 10 * log10(abs(Zxx) + 1e-12)
plt.imshow(...)
```

## 1.3 Adding Noise to the Signal

To increase the model's robustness to radio interference and complicate the classification task, we synthetically distort IQ signals by adding various types of noise. This process is implemented in a separate `NoiseAdding` module, which includes:
* generation of noisy IQ signals;
* construction of spectrograms based on distorted signals;
* saving results in an organized directory structure.

**Supported Noise Types**

At this stage, two main profiles are used:
* **AWGN (Additive White Gaussian Noise)** — uniform white noise;
* **AWGN with local adaptation** — noise whose power depends on the local signal energy.

Both implementations are located in `noise/profiles.py` and are accessed via the `get_noise_configs()` method in `noise/cpu.py`. Each noise profile is described as a pair ("tag", parameters), where the tag is used in naming the output folder, and the parameters control the distortion intensity (e.g., SNR or window size for adaptation).

Example of returned configurations:

```python
def get_noise_configs(self):
    return [
        ("awgn", {"snr_db": 20}),
        ("awgn_local", {"snr_db": 20, "window_size": 1000}),
    ]
```

> ⚠️ Also implemented in the code but not yet used:
> - tone: sinusoidal noise at a given frequency;
> - band: bandpass noise;
> - impulse: impulse spikes;
> - drift: frequency drift;
> - dropout: random dropouts;
> - gain: gain spikes;
> - phase: phase noise (jitter).
> 
> These profiles are also described in `profiles.py`, but have not been added to `get_noise_configs()` and require manual configuration.

**Processing a Single File**

The main working class is `RFUAVPipeline`. It initializes the required processor (`CPUProcessor` or `GPUProcessor`) and performs the full cycle: reading the `.iq` file, constructing the spectrogram of the original signal, generating all noisy variants.

The key method `process_single_iq()`:

Loads the IQ signal and generates its spectrogram (`generate_spectrogram`);
1. Copies data to shared memory (for multiprocessing);
2. Creates a task list for each noise profile;
3. Runs them in parallel via `multiprocessing.Pool`;
4. Each task calls the `apply_noise_and_generate()` method — it applies noise and saves the spectrogram images.

The folders are saved in the following structure:

```markdown
SAVE_PATH/
└── <Transmitter_Name>/                      # Name of the transmitter (e.g., "DJI AVATA2")
    └── <Band_Profile>/                      # Band profile (e.g., "VTSBW=40" or "default_band")
        ├── original/                        # Spectrograms of the original (clean) signals
        │   └── <filename>.png
        ├── AWGN_SNR_<value>dB/              # Spectrograms with global AWGN noise at specified SNR
        │   └── <filename>.png
        └── AWGN_Local_<value>dB_win<win>/   # Spectrograms with local AWGN noise (variable window size and SNR)
            └── <filename>.png
```
* `<Transmitter_Name>` — the name of the transmitting device (e.g., `DAUTEL EVO NANO`, `DEVENTION DEVO`, `DJI AVATA2`, etc.).
* `<Band_Profile>` — the frequency band configuration used when capturing the signal (e.g., `VTSBW=20`, `default_band`).
* `original/` — contains spectrograms generated from unmodified, clean signals.
* `AWGN_SNR_<value>dB/` — contains spectrograms with globally applied additive white Gaussian noise (AWGN) at a specified signal-to-noise ratio (SNR).
* `AWGN_Local_<value>dB_win<win>/` — contains spectrograms with locally applied AWGN, using a specific SNR and local window size (e.g., 128, 512, 2048).

**Running the Entire Pipeline**

The `main.py` file initiates the full processing of all IQ files in the specified directory:

```python
if __name__ == "__main__":
    pipeline = RFUAVPipeline(device='cpu', num_processes=min(4, cpu_count()))
    pipeline.process_all(DATA_PATH, SAVE_PATH)
```

The `process_all()` method recursively traverses the input directory, processing each `.iq` file. The results are saved in a pre-prepared folder `SAVE_PATH`, with a structure that mirrors the original but includes the noise tag.

For clarity, below are the spectrograms of signals before and after adding various types of noise.

<table>
  <!-- Drone 1 -->
  <tr>
    <th colspan="4" style="text-align: center; font-size: 18px;">DJI MAVIC3 PRO (VTSBW=10)</th>
  </tr>
  <tr>
    <td style="text-align: center;">
      <img width="384" alt="dji_mavi3_pro_original" src="https://github.com/user-attachments/assets/ef7febf3-7ce8-4d45-a1ba-20e7c97292ee" /><br />
      <i>Original</i>
    </td>
    <td style="text-align: center;">
      <img width="384" alt="dji_mavi3_pro_awgn_20" src="https://github.com/user-attachments/assets/b0848a72-0172-43ec-bcb7-3b56828cc634" /><br />
      <i>AWGN +20 dB</i>
    </td>
    <td style="text-align: center;">
      <img width="384" alt="dji_mavi3_pro_awgn_5" src="https://github.com/user-attachments/assets/f48a2ff8-54da-462f-8a0d-78fe56aff285" /><br />
      <i>AWGN +5 dB</i>
    </td>
    <td style="text-align: center;">
      <img width="384" alt="dji_mavi3_pro_awgn_-10" src="https://github.com/user-attachments/assets/672f4d1b-4604-4a6c-9169-0bbcc9db609a" /><br />
      <i>AWGN -10 dB</i>
    </td>
  </tr>
  <tr>
    <td style="text-align: center;">
      <img width="384" alt="dji_mavi3_pro_awgn_-15" src="https://github.com/user-attachments/assets/af4bd0c5-1f84-464c-96fd-3cab6c5e596c" /><br />
      <i>AWGN -15 dB</i>
    </td>
    <td style="text-align: center;">
      <img width="384" alt="dji_mavi3_pro_awgn_-20" src="https://github.com/user-attachments/assets/42ecf012-ade8-4ae8-a914-7237df0dcf95" /><br />
      <i>AWGN -20 dB</i>
    </td>
    <td style="text-align: center;">
      <img width="384" alt="dji_mavi3_pro_awgnlocal_-10_128" src="https://github.com/user-attachments/assets/a2e09532-d383-4e00-81a2-1bc8fd82db36" /><br />
      <i>AWGN Local -10 dB (win=128)</i>
    </td>
    <td style="text-align: center;">
      <img width="384" alt="dji_mavi3_pro_awgnlocal_-15_1024" src="https://github.com/user-attachments/assets/14e7bb1f-b222-432b-a177-de6f8f1eb49d" /><br />
      <i>AWGN Local -15 dB (win=1024)</i>
    </td>
  </tr>
  <!-- Drone 2 -->
  <tr>
    <th colspan="4" style="text-align: center; font-size: 18px;">DJI AVATA2 (VTSBW=60)</th>
  </tr>
  <tr>
    <td>
      <img width="384" alt="dji_avata2_original" src="https://github.com/user-attachments/assets/f7db722e-4587-4d63-85b4-5546cbd8724d" /><br />
      <i>Original</i>
    </td>
    <td>
      <img width="384" alt="dji_avata2_awgn_20" src="https://github.com/user-attachments/assets/db9206cb-f2bb-4d37-b1cb-fb8eaf6760ea" /><br />
      <i>AWGN +20 dB</i>
    </td>
    <td>
      <img width="384" alt="dji_avata2_awgn_5" src="https://github.com/user-attachments/assets/a6b1d0c3-9653-470b-a087-35de87232c2e" /><br />
      <i>AWGN +5 dB</i>
    </td>
    <td>
      <img width="384" alt="dji_avata2_awgn_-10" src="https://github.com/user-attachments/assets/a949e208-6d17-4302-9eff-9876613d0868" /><br />
      <i>AWGN -10 dB</i>
    </td>
  </tr>
  <tr>
    <td>
      <img width="384" alt="dji_avata2_awgn_-15" src="https://github.com/user-attachments/assets/abde1f14-51ba-43a7-b32f-6b601e877da3" /><br />
      <i>AWGN -15 dB</i>
    </td>
    <td>
      <img width="384" alt="dji_avata2_awgn_-20" src="https://github.com/user-attachments/assets/10fd6a78-a562-4ac3-8620-7a8b164ffe5f" /><br />
      <i>AWGN -20 dB</i>
    </td>
    <td>
      <img width="384" alt="dji_avata2_awgnlocal_-10_128" src="https://github.com/user-attachments/assets/4ffdd411-285c-4535-b0ba-7b9dc9406c97" /><br />
      <i>AWGN Local -10 dB (win=128)</i>
    </td>
    <td>
      <img width="384" alt="dji_avata2_awgnlocal_-15_1024" src="https://github.com/user-attachments/assets/470ac0ba-e9e6-42cf-afa0-2174996fe63e" /><br />
      <i>AWGN Local -15 dB (win=1024)</i>
    </td>
  </tr>
  <!-- Drone 3 -->
  <tr>
    <th colspan="4" style="text-align: center; font-size: 18px;">DAUTEL EVO NANO</th>
  </tr>
  <tr>
    <td>
      <img width="384" alt="dauntel_eve_nano_original" src="https://github.com/user-attachments/assets/5a5df8b8-768a-484d-b637-3e1f7f26c18d" /><br />
      <i>Original</i>
    </td>
    <td>
      <img width="384" alt="dauntel_eve_nano_awgn_20" src="https://github.com/user-attachments/assets/d227491f-ac43-45e1-8afa-5f0539f9079a" /><br />
      <i>AWGN +20 dB</i>
    </td>
    <td>
      <img width="384" alt="dauntel_eve_nano_awgn_5" src="https://github.com/user-attachments/assets/574fe88c-da18-4847-8c9a-437c331b617b" /><br />
      <i>AWGN +5 dB</i>
    </td>
    <td>
      <img width="384" alt="dauntel_eve_nano_awgn_-10" src="https://github.com/user-attachments/assets/601527a8-8dcb-4c3d-86a7-ae1045b72c24" /><br />
      <i>AWGN -10 dB</i>
    </td>
  </tr>
  <tr>
    <td>
      <img width="384" alt="dauntel_eve_nano_awgn_-15" src="https://github.com/user-attachments/assets/5ddeca79-4ccd-493d-91ca-eabc1cb374db" /><br />
      <i>AWGN -15 dB</i>
    </td>
    <td>
      <img width="384" alt="dauntel_eve_nano_awgn_-20" src="https://github.com/user-attachments/assets/3b1e247d-c707-44e8-8efc-e087f4f24fa2" /><br />
      <i>AWGN -20 dB</i>
    </td>
    <td>
      <img width="384" alt="dauntel_eve_nano_awgnlocal_-10_128" src="https://github.com/user-attachments/assets/b1f3e6c0-a1da-4fba-98f9-1de844a87732" /><br />
      <i>AWGN Local -10 dB (win=128)</i>
    </td>
    <td>
      <img width="384" alt="dauntel_eve_nano_awgnlocal_-15_1024" src="https://github.com/user-attachments/assets/d3578557-e621-46f1-be9f-c3c70bf8faee" /><br />
      <i>AWGN Local -15 dB (win=1024)</i>
    </td>
  </tr>
  <!-- Drone 4 -->
  <tr>
    <th colspan="4" style="text-align: center; font-size: 18px;">FLYSKY EL 18</th>
  </tr>
  <tr>
    <td>
      <img width="384" alt="flysky_el_18_original" src="https://github.com/user-attachments/assets/c6c6a614-1259-49b6-8e90-bda633760b23" /><br />
      <i>Original</i>
    </td>
    <td>
      <img width="384" alt="flysky_el_18_awgn_20" src="https://github.com/user-attachments/assets/93066dc2-b5bd-4fa4-9acb-e3440ad87c7d" /><br />
      <i>AWGN +20 dB</i>
    </td>
    <td>
      <img width="384" alt="flysky_el_18_awgn_5" src="https://github.com/user-attachments/assets/d4f927e4-9191-43d7-8cc8-893765da24a1" /><br />
      <i>AWGN +5 dB</i>
    </td>
    <td>
      <img width="384" alt="flysky_el_18_awgn_-10" src="https://github.com/user-attachments/assets/c589d4fe-77e9-4329-8963-e122074e047d" /><br />
      <i>AWGN -10 dB</i>
    </td>
  </tr>
  <tr>
    <td>
      <img width="384" alt="flysky_el_18_awgn_-15" src="https://github.com/user-attachments/assets/e09a0447-305f-439e-8025-57ca4bfd33ad" /><br />
      <i>AWGN -15 dB</i>
    </td>
    <td>
      <img width="384" alt="flysky_el_18_awgn_-20" src="https://github.com/user-attachments/assets/a94662b9-7dd3-4c5c-bc97-db2982635c55" /><br />
      <i>AWGN -20 dB</i>
    </td>
    <td>
      <img width="384" alt="flysky_el_18_awgnlocal_-10_128" src="https://github.com/user-attachments/assets/642e2383-9eae-48d0-b969-e776888229e6" /><br />
      <i>AWGN Local -10 dB (win=128)</i>
    </td>
    <td>
      <img width="384" alt="flysky_el_18_awgnlocal_-15_1024" src="https://github.com/user-attachments/assets/b3adbfec-a0bf-4852-b707-40e169f759e5" /><br />
      <i>AWGN Local -15 dB (win=1024)</i>
    </td>
  </tr>
</table>

As seen in the examples above, different types of noise affect signals from different drone models in various ways. With high levels of distortion, the spectrograms lose key features: for some devices, the video transmission signal structure disappears, while for others, the control signal with frequency hopping becomes indistinguishable. This creates opportunities for flexibly increasing the complexity of the dataset, but requires caution: excessive noise can make some spectrograms unsuitable for training, as the model will not be able to extract informative features from them.


# 2. Classification of Spectrograms
Signal classification is performed using a convolutional neural network, ResNet-18, trained to distinguish drone classes based on their spectrograms. In this section, we will describe the overall architecture, the augmentations used, metrics, and the training process.

## 2.1 Model Architecture
The pretrained `ResNet-18` model is used as the basis and adapted for the classification task:
* The last fully connected layer is replaced with `nn.Linear` corresponding to the number of drone classes;
* The rest of the architecture remains unchanged, allowing us to leverage the benefits of pretrained weights on ImageNet.

## 2.2 Image Processing
* Training:
  * `ColorJitter`, `RandomAffine`, random noise addition;
  * RandomErasing, normalization.
* Validation/Test:
  * Only soft color distortions and slight noise (if `REALISTIC_EVAL` flag is enabled).

These transformations increase the model's robustness to visual variety in the input data.

## 2.3 Dataset Generation
Training, validation, and test datasets are formed based on pre-noised spectrograms collected from individual folders. This is done using auxiliary utilities:
* `auto_select_folders`: automatic splitting of available noise conditions into train/val/test;
* `collect_balanced_datasets`: selection of balanced subsets of images for each class to avoid class imbalance.

## 2.4 Training
Training is implemented in the `train_classifier` function. Key features:
* Adam optimizer is used;
* The loss function is CrossEntropyLoss;
* The best model is saved based on the F1-macro score;
* **EarlyStopping** is applied if F1 does not improve for several epochs;
* At the end of training, the following are saved:
  * Training log (`log_classifier.txt`);
  * Launch configuration (`best_model_info.json`);
  * Confusion matrices (`confusion_matrix_val.png`, `confusion_matrix_test.png`);
  * Predictions (`val_predictions.csv`, `test_predictions.csv`);
  * Best model (`best_model.pth`).

## 2.5 Metrics
The following metrics are used to evaluate the model’s performance:
* Accuracy;
* F1-macro (main criterion);
* Confusion matrices and detailed classification reports for each label.

## 2.6 Flexible Configuration and Experiment Automation
The classifier training framework is designed to allow easy configuration and reproducibility of experiments without modifying the model code or manually duplicating datasets.

🔁 **Automatic Noise Selection**

All the noise diversity present in the dataset (band_noise, impulse_noise, dropout, etc.) is automatically scanned and collected from the subdirectories of all drones and bands. This eliminates the need to manually specify folders with noise.

```python
for drone_model in os.listdir(DATASET_PATH):
    ...
    for band_folder in os.listdir(model_path):
        ...
        for noise_folder in os.listdir(band_path):
            all_noise_folders.add(noise_folder)
```

The output is a list of unique noise conditions, which are then automatically split into `train/val/test` according to the specified strategies.

🧪 **Dataset Composition Configuration**

The composition of the datasets is controlled by constants in `data_processing.py`:

```python
TRAIN_SNR_RANGE = range(-5, 11, 5)
VAL_SNR_VALUES = [-15, -10]
TEST_SNR_VALUES = [-20, 20]

TRAIN_LOC_WINS = [128, 256, 512, 1024]
VAL_LOC_WINS = [64, 256]
TEST_LOC_WINS = [64, 1024, 2048]
```

Thus, it is possible to define:

* which **SNR levels** to use for training and validation;
* which **local noise windows** will be included in each dataset;
* and how exactly the noise combination will look in the experiment.

The function `auto_select_folders` applies these parameters, automatically grouping all noises.

🎛️ **Augmentation and Realism Management**

Augmentations are set in `classifier.py` and can easily be disabled or adapted for different modes (realistic testing, stress testing, etc.) via global flags. This allows for flexible adjustment of the aggressiveness and realism of the input data without the need to rewrite the pipeline.

💾 **Standardization of Execution**

All key parameters (dataset path, save path, training continuation flag) are centralized in `main.py`, and managing them requires changing only a single line:

```python
DATASET_PATH = "SAVE_PATH/MANY_NOISES"
SAVE_PATH = "training_output/run_004"
RESUME = True
```

This makes training runs as transparent and reproducible as possible: the same code can be applied to many configurations without duplication.

Since all training artifacts are saved in a separate directory, each run is fully self-contained and can be analyzed or reproduced in the future.

## 2.7 Analysis of Key Training Configurations and Robustness to Noise
To evaluate the impact of different training configurations on the model's robustness to noise, five experiments were conducted with varying noise ranges in the training, validation, and test datasets. Below is a summary table with the results, followed by an analytical breakdown.

| Run ID   | Train SNR Range         | Val SNR      | Test SNR     | F1 (val) | F1 (test) | Comment |
|----------|-------------------------|--------------|--------------|----------|-----------|-------------|
| run_001  | [5, 10, 15, 20]         | [-5]         | [-15]        | 0.9711   | 0.8593    | Good result, but noticeable drop with strong test noise |
| run_002  | [] (only clean signals) | [-5]         | [-15]        | 0.5029   | 0.5803    | Model doesn’t know how to handle noise — sharp drop |
| run_003  | [5, 10, 15, 20]         | [-5]         | [-10]        | 0.9747   | 0.8651    | Slightly better than run_001 — test on less extreme noise |
| run_004  | [-5, 0, 5]              | [-5]         | [-15]        | 1.0000   | 0.9500    | Confident result — generalization on -15 without direct contact |
| run_005  | [-15, 15, 20]           | [-5, -10]    | [-20]        | 1.0000   | 0.9600    | High robustness to extreme noise due to variety |

🧠 **Analysis and Conclusions**

* **Training only on clean signals was the least effective.** Experiment run_002 showed that the model, which did not see any noisy examples during training, demonstrated very low F1 scores both on validation and test. This indicates the model’s complete inability to generalize beyond clean data and emphasizes the need to include noise in the training dataset.

* **Training at moderate noise levels provides the best generalization.** Run_004, which used SNR levels from -5 to +5 dB, not only achieved a perfect F1 score on validation but also demonstrated high robustness to stronger noise on the test set (SNR -15). This indicates that moderately distorted examples help the model develop robustness to more complex cases, even if those exact cases were not seen directly during training.

* **Training on a variety of weak noise may not provide sufficient robustness.** In configurations run_001 and run_003, despite good validation metrics, the model showed less confident behavior on test data with significant noise. This suggests that just diversifying the training with "weak" noise is not enough — more representative distortions, closer to real-world challenges, are needed.

* **Including extreme noise in training can significantly increase model robustness.** Run_005, where the model was trained on SNR levels as low as -15 dB, showed excellent results even when tested on highly noisy data (SNR -20). This supports the hypothesis that including limited extreme examples in the training dataset allows the model to develop heightened resilience without losing quality on less distorted signals.

* **Moderate SNR values (e.g., -5 dB) are suitable as validation benchmarks.** Across all runs, such values consistently provided informative model evaluations and correlated well with its ability to generalize. This makes SNR -5 a convenient checkpoint for tracking progress during training and selecting the best models.

✅ **Recommendations based on analysis**

1. Basic training configuration:
* `TRAIN_SNR_RANGE = [-5, 0, 5]`
* `VAL_SNR = [-5]`
* `TEST_SNR = [-15]`
* → Maximizes quality with minimal noise.
2. For extreme conditions:
* Include `TRAIN_SNR_RANGE = [-15, 15, 20]` (or -10, -15).
* This ensures robustness to -20 and lower, but be cautious — **do not overdo it, as it may harm performance on normal signals**.
3. **Do not train only on weak noise or clean signals** — validation may be deceptively high, but the test will fail.

# 3. Directions for Future Work
Despite the achieved results, the project contains several important directions that require completion and optimization. Firstly, systematic testing of all types of noise available in the generation system is necessary, including tonal, impulsive, drift, and phase distortions. For each of them, optimal parameters will need to be determined to ensure realism and training value.

Secondly, the GPU implementation of spectrogram and noisy signal generation needs to be completed. Currently, this part of the work is done on the CPU, and in terms of time consumption, it is comparable to or even exceeds the model training time. Full transfer to the GPU will significantly improve performance in dataset generation.

An important task remains the automation of visual distinguishability assessment of spectrograms, especially in cases where noise makes signals difficult to distinguish not only for the model but also for humans. This could form the basis of dynamic filtering of "non-trainable" examples during generation.

Additionally, the model’s robustness to not only noise but also the loss of signal fragments or unstable reception needs to be studied — such scenarios are typical for real radio environments. It may be necessary to create additional types of distortions that mimic these situations.

Finally, a full evaluation of the model on real or semi-realistic drone recordings, differing from those used for generation, needs to be conducted. This will provide insights into the degree of overfitting and the real generalization capability of the classifier.