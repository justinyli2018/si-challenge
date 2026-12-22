# Garbage classifier: GUI + adversarial attack training (portable folder)

This folder is a self-contained copy of the project. Copy it anywhere, set up Python once, and you can:

- run the **web GUI**: classify photos, test attacks, input filters (defenses), CLIP second opinion;
- **train new adversarial patches** (and noise) against the trained YOLOv5 model, as in the original project;
- re-run the evaluations.

The trained model, patches, noises and autoencoder are included, so nothing needs to be retrained.

**The dataset is not in the git repo.** The web GUI does not need it. To train attacks (section 4) or re-run evaluations, copy `datasets/` from the original `garbage-full.zip` into this folder: `test` for evaluation, `train` and `val` for training.

---

## 1. What you need

| | |
|---|---|
| Python | **3.10 – 3.13** (tested on 3.10). Windows: from python.org, tick *"Add python.exe to PATH"*. |
| Internet | Only while installing (PyTorch etc.), and the first time you tick *Validate with CLIP* (1.7 GB download). |
| Disk | Folder about 0.5 GB, plus the environment: about 1.5 GB with CPU PyTorch, about 6 GB with CUDA PyTorch. |
| RAM | 8 GB or more. The training scripts load the whole training set into memory (about 3.5 GB). |
| GPU | **Not needed for the GUI.** For **attack training**, an NVIDIA GPU is strongly recommended. Tested on an RTX 3070 Laptop (8 GB): about 11 min per patch and 5 min per noise. On a CPU the same training takes hours. |

For an NVIDIA GPU you only need a recent **driver**. The CUDA toolkit comes inside the PyTorch package.

---

## 2. Install the Python environment

Everything goes into `.venv/` inside this folder, and nothing is installed system-wide. Delete `.venv/` to start over.

### Option A: one command

**Linux / macOS**: open a terminal in this folder:
```bash
./setup.sh              # Linux: PyTorch with NVIDIA CUDA support (PyPI default). macOS: Apple build.
./setup.sh --cpu        # or: CPU-only PyTorch (smaller; fine for the GUI, slow for training)
./setup.sh --cuda cu126 # or: a specific CUDA build (cu118 / cu124 / cu126 ..., see pytorch.org)
```

**Windows**: open *Command Prompt* in this folder:
```bat
setup.bat --gpu         :: PyTorch for NVIDIA GPUs (CUDA 12.4): use this to train attacks
setup.bat               :: CPU-only PyTorch (the Windows default; fine for the GUI)
```

The setup ends by running `check_env.py`, which should print **ALL OK**.

### Option B: by hand (same result)

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
# 1) PyTorch: pick ONE line (https://pytorch.org/get-started/locally/ lists all builds)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu     # CPU only
# 2) everything else
pip install -r requirements.txt
# 3) check
python check_env.py
```

With **conda**: run `conda create -n garbage python=3.10 && conda activate garbage`, then steps 1–3 above. Skip the `venv` lines, and type `python` wherever this README says `.venv/bin/python`.

### What is in `requirements.txt`

| Package | Used for |
|---|---|
| `torch`, `torchvision` | the YOLOv5 model, attack training (patches, noise), autoencoder |
| `ultralytics`, `opencv-python`, `numpy`, `pillow`, `pyyaml`, `requests`, `psutil`, `scipy` | needed by the bundled YOLOv5 code; OpenCV also does the image filters |
| `pandas`, `matplotlib`, `seaborn` | GUI tables and sweep plot, evaluation plots |
| `gradio` | the web GUI |
| `transformers` | CLIP second opinion (optional) |

The adversarial-patch code (`third_party/yolov5_adversarial/adv_patch_gen`) only needs `torch` and `numpy`, which are already listed.

---

## 3. Run the web GUI

```bash
./run.sh                       # Windows: run.bat          -> open http://127.0.0.1:7860
```
`run.sh` / `run.bat` run the setup automatically if `.venv/` is missing. Options:

| Option | |
|---|---|
| `--host 0.0.0.0` | other devices on your network can open `http://<this-computer-ip>:7860` |
| `--port 8000` | use another port |
| `--share` | temporary public `https://….gradio.live` link |
| `--max-file-size 5mb` | largest upload accepted (default `10mb`, `none` = no limit) |
| `--weights runs/<model>/weights/best.pt` | which model is selected first |

Stop it with Ctrl+C.

---

## 4. Train adversarial attacks

Run these from this folder. On Windows, replace `.venv/bin/python` with `.venv\Scripts\python`. Every run writes to `runs/…/<--name>/`.
**The GUI picks up new patches and noises automatically** the next time you start it: they appear in the *Attack* dropdown.
Pick a **new `--name`** each time. Reusing `untargeted` or `to_trash` overwrites the patches that came with the folder.

### Adversarial patches (`scripts/adv_patch.py`)

```bash
# untargeted: make the model give any wrong answer
.venv/bin/python scripts/adv_patch.py train --mode untargeted --name my_untargeted
# targeted: make everything look like one class (battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes, trash)
.venv/bin/python scripts/adv_patch.py train --mode targeted --target battery --name my_to_battery
# measure your patch(es) on the held-out test set
.venv/bin/python scripts/adv_patch.py eval --patches runs/adv_patches/my_untargeted/patch.png runs/adv_patches/untargeted/patch.png
```

| Option (train) | Default | |
|---|---|---|
| `--epochs` | 20 | passes over the 8,567 training photos |
| `--batch` | 32 | lower it (16, 8) if you get *CUDA out of memory* |
| `--lr` | 0.03 | Adam learning rate for the patch pixels |
| `--tv-mult` | 2.5 | smoothness penalty (higher = smoother, more printable patch) |
| `--side` | 0.25 0.35 | patch side range, as a fraction of the image side (0.3 means 9% of the area) |
| `--weights` | runs/garbage10_m_aug320/weights/best.pt | the model to attack |

Output in `runs/adv_patches/<name>/`:
- `patch.png`: the best patch on val (256×256, for viewing and printing);
- `patch_64.png`: the exact 64×64 one used by the GUI;
- `last.png`: the patch after the final epoch;
- `log.csv`: per-epoch log;
- `config.json`: the settings used.

For a quick test of the whole pipeline, run `--epochs 1`, which takes about 30 s on a GPU.

### Universal adversarial noise (`scripts/adv_noise.py`)

```bash
.venv/bin/python scripts/adv_noise.py train --mode untargeted --eps 8 --name my_noise_eps8
.venv/bin/python scripts/adv_noise.py train --mode targeted --target trash --eps 16 --name my_trash_eps16
.venv/bin/python scripts/adv_noise.py eval    --noises runs/adv_noise/*/noise.png
.venv/bin/python scripts/adv_noise.py samples --noises runs/adv_noise/*/noise.png    # example photos -> examples_noise/
```
`--eps` is the largest change per colour value, out of 255. The defaults are 10 epochs, batch 32, lr 0.002.

### Other scripts

| Command | What it does |
|---|---|
| `scripts/train_autoencoder.py` | retrain the denoising encoder/decoder used as an input filter (about 14 min on a GPU) |
| `scripts/defense_eval.py` | test-set accuracy of every input filter against every attack (about 20 min; `--quick` for 300 photos) |
| `scripts/evaluate.py --weights runs/<model>/weights/best.pt` | test accuracy and confusion matrix of a classifier |
| `clip_check.py --split test` | how often CLIP agrees with YOLOv5 (downloads CLIP the first time) |

---

## 5. Folder contents

```
website.py              the website: recycling assistant + the app.py tools in a second tab
recycling_rules.py      confidence threshold and what to do with each material
app.py                  classifier and attack/defense GUI (also runs on its own)
defenses.py             input filters (blur, JPEG/WebP, FFT, smoothing, bit depth, autoencoder)
clip_check.py           CLIP second opinion
check_env.py            environment self-test
scripts/                adv_patch.py, adv_noise.py, train_autoencoder.py, defense_eval.py, evaluate.py
runs/garbage10_m_aug320/   the trained classifier (weights/best.pt + opt.yaml), 94.9% test accuracy
runs/adv_patches/       trained patches (untargeted, to_trash) + logs + eval results
runs/adv_noise/         trained noises (±8, ±16; untargeted, to_trash) + logs + eval results
runs/autoencoder/       trained encoder/decoder filter
datasets/garbage10/     the dataset, not in git (see top): train 8,567 / val 1,828 / test 1,828 photos, 10 class folders
examples*/              example photos (clean, with patches)
yolov5/                 Ultralytics YOLOv5 code (AGPL-3.0)
third_party/yolov5_adversarial/  patch machinery from SamSamhuns/yolov5_adversarial (AGPL-3.0)
requirements.txt, setup.sh/.bat, run.sh/.bat
```

## 6. Troubleshooting

- **`check_env.py` says `[FAIL]`**: the line tells you which package is missing. Re-run the setup, or `pip install` that package inside `.venv`.
- **CUDA out of memory** while training: add `--batch 16`, or `--batch 8`.
- **"no CUDA GPU" even though you have one**: you installed CPU PyTorch. Run `.venv/bin/pip uninstall torch torchvision`, then install the CUDA build (Option B, step 1).
- **Odd import errors on Linux** (for example `libtorch_cuda…so` or `torchaudio`): packages from your personal `~/.local` folder are leaking in. A `.venv` ignores them by itself. With conda or another shared Python, run commands as `python -s …`, which ignores them.
- **`Cannot find empty port 7860`**: another copy is already running. Stop it, or use `--port 7861`.
- **Training is very slow**: it is running on the CPU. `check_env.py` shows which device is used.
