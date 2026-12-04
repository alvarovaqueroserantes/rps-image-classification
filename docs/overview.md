# Programming Project · *Rock · Paper · Scissors*

Multiclass image classification (`rock`, `paper`, `scissors`) comparing a **CNN trained *from scratch*** against **transfer learning**, on the [`drgfreeman/rockpaperscissors`](https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors) dataset.

- **[`project-notebook.ipynb`](project-notebook.ipynb)** — project notebook. Phase 1 (sections 1–4) is implemented; Phases 2 and 3 (sections 5–10) are placeholders for teammates.

---

## Requirements

- **Python 3.12** (TensorFlow does not currently support 3.13/3.14).
- **Kaggle CLI** configured — Account → *Create API Token* → save `kaggle.json` to `~/.kaggle/` with permissions 600. Accept the dataset terms on its Kaggle page.

> On macOS with Homebrew: `brew install python@3.12`.

---

## Getting Started

```bash
# 1. Clonar el repo
git clone <url-del-repo>
cd viu-project

# 2. Crear el entorno virtual con Python 3.12
python3.12 -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows

# 3. Instalar dependencias
pip install -r requirements.txt
```

---

## Running the Notebook

### Option A · VS Code (recommended)

1. Open the project folder in VS Code.
2. Open `project-notebook.ipynb`.
3. Kernel picker (top right) → **Select Another Kernel** → **Python Environments** → choose `.venv (Python 3.12)`.
4. **Run All**. The first cell of the notebook takes care of downloading the dataset from Kaggle if it is not already present.

### Option B · Command line

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace project-notebook.ipynb
```

---

## What the Notebook Generates When Run

| Artifact | Source | Purpose |
| --- | --- | --- |
| `rps_data/rps-cv-images/` | Automatic download via Kaggle CLI | Dataset images (2,188 PNG, 300×200). |
| `splits.csv` | Section 4.1 | Immutable manifest with the `train`/`val`/`test` assignment (stratified 70/15/15) that Phases 2 and 3 must use as is. |
| In-memory objects | Section 4 | `build_datasets(strategy)`, `data_augmentation`, `class_weight` and constants — shared contract between phases. |

`rps_data/` and `.venv/` are listed in `.gitignore`; **do not commit them**.

---

## Repository Structure

```
.
├── project-notebook.ipynb       # notebook del equipo (Fase 1 lista, 2 y 3 pendientes)
├── image-classification.ipynb   # enunciado original de la asignatura
├── README.md
├── requirements.txt
├── .gitignore
├── rps_data/    (gitignored — se regenera con la celda de descarga)
├── splits.csv   (gitignored — se regenera al ejecutar la sección 4.1)
└── .venv/       (gitignored — se regenera con `pip install -r requirements.txt`)
```

---

## Troubleshooting

- **The kernel crashes when running the first cell** → you are almost certainly using Python 3.13 or 3.14. Check with `python --version` inside the kernel; it must be 3.12.x.
- **`kaggle datasets download` fails with 403** → you have not accepted the dataset terms. Visit the dataset page on Kaggle and click *Download* once (this accepts them), then retry.
- **`No module named 'tensorflow'`** → the kernel selected in VS Code is not the project's `.venv`. Change it from the kernel picker.
- **VS Code does not list the `.venv`** → register the kernel manually: `.venv/bin/python -m ipykernel install --user --name viu-project --display-name "Python 3.12 (viu-project)"`.
