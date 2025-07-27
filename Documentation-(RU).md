# 📘 Введение
Этот проект посвящён задаче классификации беспилотников (дронов) по их радиочастотным сигналам. Мы создаём синтетический датасет с различными типами шума и уровнями SNR, преобразуем сигналы в спектрограммы и обучаем модель машинного обучения, способную различать дронов даже в условиях сильных помех.

Проект состоит из двух основных частей:

1. **Генерация искажённых сигналов и спектрограмм**  
   Синтезируем множество вариантов шума, добавляем их к оригинальным сигналам и сохраняем результат в виде спектрограмм.

2. **Обработка данных и обучение классификатора**  
   Подготавливаем датасеты, применяем трансформации, запускаем обучение модели, валидируем и тестируем её на разных уровнях шума.

> ⚠️ **Источники**  
> Данные, используемые в данном проекте, основаны на предварительно собранных сигналах из другого проекта.  
> Алгоритм обработки и структура пайплайна вдохновлены методикой, представленной авторами статьи:  
> 
> [RFUAV: A Benchmark Dataset for Unmanned Aerial Vehicle Detection and Identification](https://arxiv.org/pdf/2503.09033)  
> [GitHub-репозиторий авторов](https://github.com/kitoweeknd/RFUAV)

Проект изначально ориентирован на реалистичность, масштабируемость и гибкость в конфигурации экспериментов. Код легко адаптировать под новые шумы, частоты, форматы или архитектуры моделей.

# 1. Генерация искажённых сигналов и спектрограмм

## 1.1 Исходные данные
Входными данными для проекта являются радиосигналы дронов, записанные в формате `.iq` (In-phase и Quadrature компоненты). Каждая запись представляет собой фрагмент комплексного радиосигнала, захваченного при помощи SDR-приёмника с частотой дискретизации **100 МГц**.

**🗂 Пример файла:**  
`DJI MINI4 PRO/VTSBW=10/pack1_0-1s.iq`  
**📈 Длительность:** 1 секунда  
**🔢 Тип:** float32, чередующиеся значения I и Q  
**📡 Частота дискретизации:** 100 МГц

### 🔍 Визуализация IQ-сигнала
Перед тем как приступить к генерации спектрограмм, полезно взглянуть на структуру сигнала в двух представлениях:

#### ✅ Временная область
Мы отображаем первые 1000 отсчётов по компонентам I и Q, чтобы оценить динамику сигнала.

📉 *Пример графика:*  
![iq_time_plot](https://github.com/user-attachments/assets/258bd5ea-e8c7-4e61-a791-95d839192433)

#### ✅ Частотная область (амплитудный спектр)
С помощью БПФ строим спектр сигнала, отображающий распределение энергии по частотам.

📉 *Пример спектра:*  
![iq_freq_plot](https://github.com/user-attachments/assets/f3195c59-4b39-4905-85d4-8174dd220f18)

---

## 1.2 Построение спектрограмм исходного сигнала

На данном этапе мы преобразуем комплексные радиосигналы, представленные в формате `.iq`, в визуальные спектрограммы. Эти изображения затем используются как входные данные для будущей задачи классификации. Спектрограммы позволяют наглядно представить временно-частотные характеристики сигнала, что особенно полезно при анализе влияния различных шумов.

Входные `.iq`-файлы содержат комплексные отсчёты радиосигнала, записанного с фиксированной частотой дискретизации (в нашем случае — **100 МГц**). Каждый отсчёт состоит из двух вещественных значений: I (in-phase) и Q (quadrature). Из этих значений формируется массив комплексных чисел:

```python
complex_signal = I + jQ
```

### ⚙️ Алгоритм построения спектрограммы

1. **Разделение на сегменты**  
   Для получения временного разрешения сигнал разбивается на короткие сегменты фиксированной длительности (например, 0.1 секунды). Таким образом, из одного файла формируется несколько спектрограмм. Это позволяет получить "видеоряд" развития сигнала во времени.

2. **STFT-преобразование**  
   Для каждого сегмента выполняется кратковременное преобразование Фурье (STFT), позволяющее оценить распределение энергии по частоте на каждом временном интервале. Мы используем `scipy.signal.stft` с параметрами:  
   - `nperseg = 1024` (размер окна)  
   - окно Хэмминга (`hamming`)  
   - `return_onesided=False` — так как работаем с комплексным сигналом, сохраняем полную информацию.

3. **FFT-сдвиг**  
   После вычисления STFT результат сдвигается с помощью `np.fft.fftshift`, чтобы нулевая частота оказалась в центре спектра. Это делает изображение симметричным относительно центра частотной оси.

4. **Перевод в dB**  
   Модуль комплексного спектра преобразуется в логарифмическую шкалу (dB), что делает слабые компоненты сигнала более заметными:  
   `spectrum_db = 10 * log10(|Zxx| + ε)`  
   Здесь `ε = 1e-12` используется для предотвращения логарифма от нуля.

5. **Визуализация и сохранение**  
   Полученное изображение спектрограммы сохраняется в формате `.jpg` без осей и отступов. Используется цветовая карта `hsv`, которая хорошо визуализирует различия в частотном составе сигнала.

---

### 🖼 Пример визуализации

![pack1_0-1s_frame_0000](https://github.com/user-attachments/assets/ed0451d9-2676-4c37-b6fb-14521500506a)

---

### 📁 Структура выходных файлов

Каждый `.iq`-файл после обработки сохраняется в папку `original/`, при этом структура директорий (например, по диапазонам) сохраняется.

Внутри папки создаются спектрограммы с именами вида:  
- `pack1_0-1s_frame_0000.jpg`  
- `pack1_0-1s_frame_0001.jpg`  
- ...

**Пример:**
```markdown
MANY_NOISES/
└── DJI MAVIC3 PRO/
    └── original/
        └── VTSBW=10/
            ├── pack1_0-1s_frame_0000.jpg
            ├── pack1_0-1s_frame_0001.jpg
            └── ...
```

### 🧩 Где в коде реализована логика
Вызов обработки оригинального сигнала находится в методе `process_single_iq` класса `RFUAVPipeline`:

```python
self.processor.generate_spectrogram(complex_signal, original_dir, base_name)
```

Сама функция `generate_spectrogram` реализована в `CPUProcessor` и содержит логику STFT, логарифмирования, визуализации и сохранения:

```python
f, t, Zxx = stft(...)
Zxx = fftshift(...)
spectrum_db = 10 * log10(abs(Zxx) + 1e-12)
plt.imshow(...)
```

## 1.3 Добавление шума к сигналу

Для повышения устойчивости модели к радиопомехам и усложнения задачи классификации, мы синтетически искажаем IQ-сигналы, добавляя к ним различные типы шумов. Этот процесс реализован в отдельном модуле `NoiseAdding`, который включает:
* генерацию зашумлённых IQ-сигналов;
* построение спектрограмм на основе искажённых сигналов;
* сохранение результатов в организованной структуре каталогов.

**Поддерживаемые типы шумов**

На текущем этапе используются два основных профиля:
* **AWGN (Additive White Gaussian Noise)** — равномерный белый шум;
* **AWGN с локальной адаптацией** — шум, мощность которого зависит от локальной энергии сигнала.

Обе реализации находятся в `noise/profiles.py` и подключаются через метод `get_noise_configs()` в `noise/cpu.py`. Каждый шумовой профиль описывается как пара ("тег", параметры), где тег используется при формировании имени выходной папки, а параметры — для управления интенсивностью искажения (например, SNR или размер окна адаптации).

Пример возвращаемых конфигураций:

```python
def get_noise_configs(self):
    return [
        ("awgn", {"snr_db": 20}),
        ("awgn_local", {"snr_db": 20, "window_size": 1000}),
    ]
```

> ⚠️ Также в коде реализованы, но пока не используются:
> - tone: синусоидальный шум на заданной частоте;
> - band: полосовой шум;
> - impulse: импульсные выбросы;
> - drift: частотный дрейф;
> - dropout: случайные обнуления;
> - gain: скачки усиления;
> - phase: фазовый шум (джиттер).
> 
> Эти профили также описаны в `profiles.py`, но не добавлены в `get_noise_configs()` и требуют ручной настройки.

**Обработка одного файла**

Основной рабочий класс — `RFUAVPipeline`. Он инициализирует нужный обработчик (`CPUProcessor `или `GPUProcessor`) и выполняет полный цикл: чтение `.iq` файла, построение спектрограммы оригинального сигнала, генерация всех вариантов с шумами.

Ключевой метод `process_single_iq()`:

Загружает IQ-сигнал и строит его спектрограмму (`generate_spectrogram`);
1. Копирует данные в shared memory (для multiprocessing);
2. Создаёт список задач на каждый шумовой профиль;
3. Запускает их параллельно через `multiprocessing.Pool`;
4. Каждая задача вызывает метод `apply_noise_and_generate()` — он применяет шум и сохраняет изображения спектрограмм.

Папки сохраняются в следующей структуре:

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
* `<Transmitter_Name>` — имя передающего устройства (например, `DAUTEL EVO NANO`, `DEVENTION DEVO`, `DJI AVATA2` и т. д.).
* `<Band_Profile>` — конфигурация диапазона, используемая при захвате сигнала (например, `VTSBW=20`, `default_band`).
* `original/` — содержит спектрограммы, созданные из немодифицированных, чистых сигналов.
* `AWGN_SNR_<value>dB/` — содержит спектрограммы с глобально примененным аддитивным белым гауссовым шумом (AWGN) при заданном отношении сигнал/шум (SNR).
* `AWGN_Local_<value>dB_win<win>/` — содержит спектрограммы с локально примененным AWGN, используя конкретное SNR и размер локального окна (например, 128, 512, 2048).

**Запуск всего пайплайна**

Файл `main.py` запускает полную обработку всех IQ-файлов в указанной директории:
```python
if __name__ == "__main__":
    pipeline = RFUAVPipeline(device='cpu', num_processes=min(4, cpu_count()))
    pipeline.process_all(DATA_PATH, SAVE_PATH)
```

Метод `process_all()` рекурсивно обходит входную директорию, обрабатывая каждый `.iq` файл. Результаты сохраняются в заранее подготовленную папку `SAVE_PATH`, структура которой повторяет исходную с добавлением тега шума.

Для наглядности ниже представлены спектрограммы сигналов до и после добавления различных шумов.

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

Как видно из приведённых примеров, различные типы шумов по-разному воздействуют на сигналы от разных моделей дронов. При высоком уровне искажений спектрограммы теряют ключевые особенности: у одних устройств исчезает структура сигнала видеопередачи, у других — становится неразличимым управляющий сигнал с частотной перестройкой (frequency-hopping). Это создаёт возможности для гибкого увеличения сложности датасета, но требует осторожности: чрезмерный шум может сделать часть спектрограмм непригодными для обучения, поскольку модель не сможет извлечь из них информативные признаки.


# 2. Классификация спектрограмм
Классификация сигналов осуществляется с помощью сверточной нейронной сети ResNet-18, обученной различать классы дронов по их спектрограммам. В этом разделе мы опишем общую архитектуру, используемые аугментации, метрики и процесс обучения модели.

## 2.1 Архитектура модели
В качестве основы используется предобученная модель `ResNet-18`, которая была адаптирована под задачу классификации:
* Последний полносвязный слой заменяется на `nn.Linear`, соответствующий количеству классов дронов;
* Остальная часть архитектуры остается неизменной, что позволяет использовать преимущества предварительно обученных весов на ImageNet.

## 2.2 Обработка изображений
* Обучение:
* * `ColorJitter`, `RandomAffine`, случайное добавление шума;
* * RandomErasing, нормализация.
* Валидация/тест:
* * Только мягкие цветовые искажения и небольшой шум (если включён флаг `REALISTIC_EVAL`).

Эти преобразования увеличивают устойчивость модели к визуальному разнообразию входных данных.

## 2.3 Формирование выборок
Тренировочные, валидационные и тестовые выборки формируются на основе заранее зашумленных спектрограмм, собранных из отдельных папок. Для этого используются вспомогательные утилиты:
* `auto_select_folders`: автоматическое разбиение доступных шумовых условий на train/val/test;
* `collect_balanced_datasets`: выбор сбалансированных подмножеств изображений для каждого класса, чтобы избежать дисбаланса.

## 2.4 Обучение
Обучение реализовано в функции `train_classifier`. Важные особенности:
* Используется оптимизатор Adam;
* Функция потерь — CrossEntropyLoss;
* Сохраняется лучшая модель по значению F1-макро;
* Применяется **EarlyStopping**, если F1 не улучшается в течение нескольких эпох;
* В конце обучения сохраняются:
* * Лог обучения (`log_classifier.txt`);
* * Конфигурация запуска (`best_model_info.json`);
* * Матрицы ошибок (`confusion_matrix_val.png`, `confusion_matrix_test.png`);
* * Предсказания (`val_predictions.csv`, `test_predictions.csv`);
* * Лучшая модель (`best_model.pth`).

## 2.5 Метрики
Для оценки производительности модели используются:
* Accuracy;
* F1-макро (основной критерий);
* Матрицы ошибок и детализированные классификационные отчёты по каждой метке.

## 2.6 Гибкая настройка и автоматизация экспериментов
Фреймворк обучения классификатора разработан так, чтобы эксперименты можно было легко настраивать и воспроизводить, не меняя код модели и не дублируя датасеты вручную.

🔁 **Автоматический выбор шумов**

Всё шумовое разнообразие, присутствующее в датасете (band_noise, impulse_noise, dropout, и др.), автоматически сканируется и собирается из поддиректорий всех дронов и диапазонов. Это избавляет от необходимости вручную указывать папки с шумами.

```python
for drone_model in os.listdir(DATASET_PATH):
    ...
    for band_folder in os.listdir(model_path):
        ...
        for noise_folder in os.listdir(band_path):
            all_noise_folders.add(noise_folder)
```

На выходе получается список уникальных шумовых условий, которые затем автоматически делятся на `train/val/test` согласно заданным стратегиям.

🧪 **Настройка состава выборок**

Состав выборок управляется константами в `data_processing.py`:

```python
TRAIN_SNR_RANGE = range(-5, 11, 5)
VAL_SNR_VALUES = [-15, -10]
TEST_SNR_VALUES = [-20, 20]

TRAIN_LOC_WINS = [128, 256, 512, 1024]
VAL_LOC_WINS = [64, 256]
TEST_LOC_WINS = [64, 1024, 2048]
```

Таким образом, можно задать:

* какие **уровни SNR** использовать в тренировке и валидации;
* какие **окна локального шума** попадут в каждую выборку;
* и как именно будет выглядеть комбинация шумов в эксперименте.

Функция auto_select_folders применяет эти параметры, разбивая все шумы на группы автоматически.

🎛️ **Управление аугментациями и реализмом**

Аугментации задаются в `classifier.py` и легко отключаются или адаптируются для разных режимов (реалистичная проверка, стресс-тест и т.д.) через глобальные флаги. Это позволяет гибко регулировать степень агрессивности и реалистичности входных данных без необходимости переписывать пайплайн.

💾 **Стандартизация запуска**

Все ключевые параметры (путь к датасету, путь сохранения, флаг продолжения обучения) централизованы в `main.py`, и управление ими требует изменения только одной строки:

```python
DATASET_PATH = "SAVE_PATH/MANY_NOISES"
SAVE_PATH = "training_output/run_004"
RESUME = True
```

Это делает запуск обучения максимально прозрачным и повторяемым: один и тот же код можно применять ко множеству конфигураций без дублирования.

Так как все артефакты обучения записываются в отдельную директорию - каждый запуск полностью самодостаточен и может быть проанализирован или воспроизведён в будущем.