# Attack2Defense

**Can a neural network be fooled by changes you cannot see? Yes. This project measures it, then trains a model that resists it.**

[![CI](https://github.com/priyanka039/attack2defense/actions/workflows/ci.yml/badge.svg)](https://github.com/priyanka039/attack2defense/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![React](https://img.shields.io/badge/React-19-61DAFB)

Attack2Defense trains a CIFAR-10 image classifier, attacks it with **FGSM** and **PGD** (changing every pixel by at most 2 brightness levels out of 255), and defends it with **adversarial training**. Everything runs from a guided web app or the command line.

Tests live in the tests folder.

![Start here page: the project question and the headline result](docs/screenshots/readme-guide.png)

| ResNet-18 on 10,000 test images | Clean images | After a PGD attack |
| :--- | :---: | :---: |
| No defense | 93.6% | **6.1%** |
| PGD adversarial training | 90.7% | **78.9%** |

The attack destroys an undefended model; adversarial training recovers most of it, 1.1 points short of the 80% target.

**Contents:** [Results](#results) · [Screenshots](#screenshots) · [Quick start](#quick-start) · [What you can do](#what-you-can-do) · [How it works](#how-it-works) · [Documentation](#documentation) · [References](#references)

---

<!-- results:start -->
## Results

Undefended ResNet-18 falls from 93.6% on clean images to 6.1% under 10-step PGD. Adversarial training recovers **78.9%** under the same attack (+72.8 points) and costs 3.0 points on clean images. The 80% robustness target is 1.1 points away.

| Model | Clean | FGSM | PGD-10 | Drop under PGD | 80% target |
| --- | --- | --- | --- | --- | --- |
| ResNet-18, no defense | 93.6% | 31.7% | 6.1% | 87.5 pts | not met |
| ResNet-18, FGSM adversarial training | 91.4% | 79.1% | 77.9% | 13.5 pts | not met |
| ResNet-18, PGD adversarial training | 90.7% | 79.9% | 78.9% | 11.7 pts | not met |

![Clean, FGSM and PGD accuracy for every model](docs/figures/overall_accuracy.png)

Before-and-after attack images, per-class numbers, and stronger-attack sweeps are in [REPORT.md](REPORT.md).
<!-- results:end -->

---

## Screenshots

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/readme-attack-lab.png" alt="Attack lab: a PGD attack makes the model call a cat an airplane">
      <p align="center"><b>Attack lab</b>: fool a model in three steps, with a plain-English explanation</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/readme-dashboard.png" alt="Dashboard with headline numbers and attack examples">
      <p align="center"><b>Dashboard</b>: the reported results, public, no login</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/readme-training.png" alt="Training screen with defense options and per-epoch charts">
      <p align="center"><b>Training</b>: pick a defense and a preset, watch accuracy per epoch</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/readme-evaluation.png" alt="Evaluation screen comparing models across attack budgets">
      <p align="center"><b>Evaluation</b>: every model on the same images and attacks</p>
    </td>
  </tr>
</table>

Dark and light themes are both built in. Every screen is described in the [user guide](docs/USER_GUIDE.md).

---

## Quick start

You need **Python 3.10+** and **Node 20+**.

**1. Install** (once)

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[api,dev]"
cd frontend && npm install && cd ..
```

On a machine with an NVIDIA GPU, install the matching CUDA build of PyTorch instead.

**2. Start the API and the UI** (two terminals)

```bash
python -m uvicorn backend.app.main:create_app --factory --port 8000
```

```bash
cd frontend && npm run dev
```

**3. Open [http://localhost:5173](http://localhost:5173).** The first visit opens **Start here**, which explains the project and shows a setup checklist. Create an account to run attacks and training.

**4. Check what is installed** (optional)

```bash
python -m attack2defense doctor
```

Live attacks on the reported ResNet-18 models need their `best.pt` files from the Colab run. Install them with `python scripts/install_checkpoints.py <folder or zip>` ([details](docs/checkpoints.md)). Without them, the reported numbers still show, and you can train a small model in the app in about a minute.

---

## What you can do

| Screen | What it is for | Login |
| :--- | :--- | :---: |
| **Start here** | The question, the result in one chart, the four stages, a glossary, a setup checklist | No |
| **Dashboard** | Reported results: headline numbers, before-and-after images, stronger-attack sweep | No |
| **Attack lab** | Choose a model, an image and FGSM or PGD; see the attack explained; compare two models side by side | Yes |
| **Training** | Train with no defense, FGSM, PGD or noise training from a preset; watch accuracy per epoch | Yes |
| **Evaluation** | Attack several models on the same images at several strengths; flag results below a pass mark; export CSV or JSON | Yes |
| **Certified defense** | Randomized smoothing: a *provable* L2 radius, kept separate from attack accuracy | To start jobs |
| **Models and data** | Every model with its numbers and status, plus the CIFAR-10 test images | No |

Colour always means the same thing: **teal** is clean or defended, **pink** is attacked or fooled, **amber** is the 80% target. Every technical term has a **?** with a plain-English definition.

---

## How it works

```mermaid
flowchart LR
    colab[Colab GPU notebook] --> ckpt[checkpoints]
    colab --> results[results CSVs]
    data[CIFAR-10] --> pkg[attack2defense package]
    ckpt --> pkg
    pkg --> api[FastAPI backend]
    results --> api
    api --> ui[React UI]
```

The attacks, training and evaluation live in one Python package. The API only calls that package, and the UI only calls the API, so the browser runs exactly the code that produced the reported numbers.

- **Threat model.** Pixels are in `[0, 1]`, and normalization happens inside the model, so attacks edit real intensities. The attacker may change every channel of every pixel by at most ε = 2/255 (L-infinity, untargeted, true label).
- **Attacks.** FGSM takes one signed gradient step of size ε. PGD takes 10 steps of 2.5·ε/10 from a random start, projecting back into the ε-ball after each.
- **Defenses.** `clean` is the baseline. `fgsm` is fast adversarial training (Wong et al.). `pgd` is multi-step adversarial training (Madry et al.). `gaussian` is noise training for randomized smoothing (Cohen et al.).
- **Honest evaluation.** The best checkpoint is chosen on a validation split taken from the training data; the 10,000-image test set is used only for the reported numbers.

| Folder | Contents |
| :--- | :--- |
| `attack2defense/` | FGSM, PGD, training, evaluation, smoothing, setup check, CLI |
| `backend/app/` | FastAPI: auth, background jobs, models, datasets, attack and evaluation endpoints |
| `frontend/` | React, TypeScript, Tailwind CSS, Recharts |
| `notebooks/` | The Colab GPU recipe used for the report |
| `scripts/` | Colab packaging, report builder, checkpoint installer, PDF export |
| `tests/` | Package and API tests |
| `docs/` | Guides, API reference, figures, screenshots |

<details>
<summary><b>Reproduce the reported numbers</b> (GPU)</summary>

<br>

The ResNet-18 runs need a GPU. A free Colab T4 trains the three main models in about 2 to 3 hours.

1. `python scripts/package_for_colab.py`
2. Open `notebooks/run_experiments_colab.ipynb`, switch to a GPU runtime, upload the zip and run every cell.
3. Download `results.zip` and the `best.pt` files, then run:

```bash
python scripts/build_report.py --results results.zip
python scripts/install_checkpoints.py path/to/downloads
```

This regenerates `REPORT.md`, `docs/figures/`, `docs/results_tables.md` and the Results section above. Extra notebook cells add Imagenette, certification and AutoAttack/CW.

</details>

<details>
<summary><b>Command line</b></summary>

<br>

```bash
# Defended ResNet-18 (GPU recipe)
python -m attack2defense train --model resnet18 --mode pgd --optimizer sgd --lr 0.1 \
    --scheduler onecycle --epochs 30 --output-dir outputs/resnet18_pgd

# Evaluate on the test set at 2/255, 4/255 and 8/255
python -m attack2defense evaluate --checkpoint outputs/resnet18_pgd/best.pt --sweep --threshold 0.8

# CPU-friendly demo
python -m attack2defense train --model small_cnn --mode fgsm --epochs 5
```

| Flag | What it does |
| :--- | :--- |
| `--mode` | `clean`, `fgsm`, `pgd` or `gaussian` |
| `--dataset` | `cifar10` (default) or `imagenette` |
| `--adv-ratio` | Share of each training batch that is attacked (0 to 1) |
| `--threshold` | Flag robust accuracy below this value |
| `--sigma` | Noise scale for Gaussian training and `certify` |

Other commands: `compare`, `benchmark` (ImageNet ResNet-50 vs ViT-B/16), `certify`, `benchmark-attacks` (CW and AutoAttack) and `doctor`.

</details>

<details>
<summary><b>Tests</b></summary>

<br>

```bash
python -m pytest tests -q
python -m ruff check . && python -m ruff format --check .
cd frontend && npm test && npm run build
```

GitHub Actions runs the same checks on every push to `main`. See [DEVELOPMENT.md](docs/DEVELOPMENT.md) for what each suite covers.

</details>

---

## Documentation

| Document | Read it when you want to |
| :--- | :--- |
| [User guide](docs/USER_GUIDE.md) | Use the app, screen by screen |
| [Demo script](docs/DEMO_SCRIPT.md) | Present the app, with the reasoning behind each screen |
| [Report](REPORT.md) | See every number, figure and per-class result |
| [Architecture](docs/ARCHITECTURE.md) | Understand how the package, API and UI fit together |
| [API reference](docs/API.md) | Call the backend directly |
| [Development](docs/DEVELOPMENT.md) | Set up, test or extend the project |
| [Evaluation guide](docs/EVALUATION_GUIDE.md) ([PDF](docs/EVALUATION_GUIDE.pdf)) | Explain the project in a review or viva |
| [Checkpoints](docs/checkpoints.md) | Install the trained weights |
| [PRD checklist](docs/prd_checklist.md) · [Changelog](CHANGELOG.md) | Check requirements and changes |

---

## References

1. Goodfellow, Shlens, Szegedy. *[Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572).* ICLR 2015.
2. Madry et al. *[Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083).* ICLR 2018.
3. Wong, Rice, Kolter. *[Fast is Better than Free: Revisiting Adversarial Training](https://arxiv.org/abs/2001.03994).* ICLR 2020.
4. Cohen, Rosenfeld, Kolter. *[Certified Adversarial Robustness via Randomized Smoothing](https://arxiv.org/abs/1902.02918).* ICML 2019.
5. Croce, Hein. *[Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks](https://arxiv.org/abs/2003.01690).* ICML 2020.
