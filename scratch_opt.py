#!/usr/bin/env python3
"""
Grid de optimizacion de data augmentation para CNN scratch.

- Reutiliza el flujo del notebook (splits.csv, arquitectura, callbacks, metricas).
- Ejecuta 10 experimentos (niveles de augmentation 1..10).
- Guarda por nivel: history.json, training_curves.png, confusion_matrix.csv/png, metrics.json.
- Genera resumen y comparativa visual en HTML para elegir el mejor nivel.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


SEED = 42
IMG_SIZE_SCRATCH = (150, 150)
BATCH_SIZE = 32
EPOCHS = 25


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


@dataclass
class ExperimentConfig:
    name: str
    aug_level: int
    aug_params: Dict[str, float]
    use_augmentation: bool = True
    use_batchnorm: bool = False
    dropout_rate: float = 0.00
    use_l2: bool = False
    l2_value: float = 1e-4
    initial_lr: float = 1e-4
    epochs: int = EPOCHS


class EpochProgressCallback(tf.keras.callbacks.Callback):
    """Progress bar por epoca para entrenamiento en terminal."""

    def __init__(self, desc: str):
        super().__init__()
        self.desc = desc
        self._bar = None

    def on_train_begin(self, logs=None):
        if tqdm is None:
            return
        epochs = int(self.params.get("epochs", 0))
        self._bar = tqdm(total=epochs, desc=self.desc, unit="epoch", leave=False)

    def on_epoch_end(self, epoch, logs=None):
        if self._bar is None:
            return
        logs = logs or {}
        self._bar.update(1)
        self._bar.set_postfix(
            {
                "loss": f"{logs.get('loss', np.nan):.4f}",
                "val_loss": f"{logs.get('val_loss', np.nan):.4f}",
                "acc": f"{logs.get('accuracy', np.nan):.4f}",
                "val_acc": f"{logs.get('val_accuracy', np.nan):.4f}",
            }
        )

    def on_train_end(self, logs=None):
        if self._bar is not None:
            self._bar.close()


def build_datasets_from_manifest(
    manifest_path: Path,
    img_size: tuple[int, int] = IMG_SIZE_SCRATCH,
    batch_size: int = BATCH_SIZE,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, List[str]]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"No existe el manifiesto: {manifest_path}")

    df = pd.read_csv(manifest_path)
    required = {"path", "label", "label_idx", "split"}
    if not required.issubset(df.columns):
        missing = sorted(list(required - set(df.columns)))
        raise ValueError(f"El manifiesto no tiene columnas requeridas: {missing}")

    class_names = sorted(df["label"].astype(str).unique().tolist())

    train_df = df[df["split"].str.lower() == "train"].reset_index(drop=True)
    val_df = df[df["split"].str.lower() == "val"].reset_index(drop=True)
    test_df = df[df["split"].str.lower() == "test"].reset_index(drop=True)

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError("Splits vacios en el manifiesto. Revisa train/val/test.")

    autotune = tf.data.AUTOTUNE

    def _decode(path: tf.Tensor, target_size: tuple[int, int]) -> tf.Tensor:
        img = tf.io.decode_png(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, target_size, method="bilinear")
        img = tf.cast(img, tf.float32) / 255.0
        return img

    def _make(part_df: pd.DataFrame, training: bool) -> tf.data.Dataset:
        ds = tf.data.Dataset.from_tensor_slices(
            (
                part_df["path"].astype(str).values,
                part_df["label_idx"].astype(np.int32).values,
            )
        )
        ds = ds.map(lambda p, y: (_decode(p, img_size), y), num_parallel_calls=autotune)
        ds = ds.cache()
        if training:
            ds = ds.shuffle(len(part_df), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.batch(batch_size).prefetch(autotune)
        return ds

    return _make(train_df, True), _make(val_df, False), _make(test_df, False), class_names


def aug_params_from_level(level: int) -> Dict[str, float]:
    """
    Escala lineal de severidad (1..10) en rangos razonables.
    level=1 -> muy suave, level=10 -> cercano a strong del notebook.
    """
    if level < 1 or level > 10:
        raise ValueError("aug_level debe estar en [1, 10]")

    low = {
        "rotation": 0.02,
        "zoom": 0.02,
        "translation": 0.00,
        "contrast": 0.03,
        "brightness": 0.02,
    }
    high = {
        "rotation": 0.18,
        "zoom": 0.20,
        "translation": 0.12,
        "contrast": 0.22,
        "brightness": 0.18,
    }

    t = (level - 1) / 9.0
    return {k: float(low[k] + t * (high[k] - low[k])) for k in low.keys()}


def build_data_augmentation(params: Dict[str, float], seed: int = SEED) -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(params["rotation"], seed=seed),
            tf.keras.layers.RandomZoom(params["zoom"], seed=seed),
            tf.keras.layers.RandomTranslation(params["translation"], params["translation"], seed=seed),
            tf.keras.layers.RandomContrast(params["contrast"], seed=seed),
            tf.keras.layers.RandomBrightness(params["brightness"], value_range=(0.0, 1.0), seed=seed),
        ],
        name="data_augmentation_opt",
    )


def build_model(cfg: ExperimentConfig, num_classes: int = 3, img_size: tuple[int, int] = IMG_SIZE_SCRATCH) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(*img_size, 3), name="image")
    x = inputs
    if cfg.use_augmentation:
        x = build_data_augmentation(cfg.aug_params)(x)

    kreg = tf.keras.regularizers.l2(cfg.l2_value) if cfg.use_l2 else None

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_regularizer=kreg)(x)
        if cfg.use_batchnorm:
            x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPool2D()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=kreg)(x)
    x = tf.keras.layers.Dropout(cfg.dropout_rate, seed=SEED)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="probs", kernel_regularizer=kreg)(x)

    return tf.keras.Model(inputs, outputs, name=f"cnn_{cfg.name}")


def collect_true_labels(ds: tf.data.Dataset) -> np.ndarray:
    ys = []
    for _, y in ds:
        ys.append(y.numpy())
    return np.concatenate(ys, axis=0).astype(np.int32)


def save_confusion_png(cm: np.ndarray, class_names: List[str], out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(class_names)), class_names, rotation=20)
    ax.set_yticks(range(len(class_names)), class_names)

    thr = cm.max() * 0.55 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thr else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def macro_f1_from_cm(cm: np.ndarray) -> float:
    cm = cm.astype(float)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)
    return float(np.mean(f1))


def run_experiment(
    cfg: ExperimentConfig,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
    class_names: List[str],
    out_dir: Path,
) -> Dict[str, float]:
    exp_dir = out_dir / cfg.name
    exp_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg, num_classes=len(class_names), img_size=IMG_SIZE_SCRATCH)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.initial_lr, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    ckpt = exp_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(filepath=str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
    ]
    if tqdm is not None:
        callbacks.append(EpochProgressCallback(desc=f"{cfg.name}"))

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs,
        callbacks=callbacks,
        verbose=0 if tqdm is not None else 2,
    )
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)

    hist = history.history
    with (exp_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)

    ep = range(1, len(hist.get("loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(ep, hist.get("loss", []), label="train_loss")
    axes[0].plot(ep, hist.get("val_loss", []), label="val_loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(ep, hist.get("accuracy", []), label="train_acc")
    axes[1].plot(ep, hist.get("val_accuracy", []), label="val_acc")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    curve_png = exp_dir / "training_curves.png"
    fig.savefig(curve_png, dpi=140, bbox_inches="tight")
    plt.close(fig)

    y_true = collect_true_labels(test_ds)
    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1).astype(np.int32)

    cm = np.zeros((len(class_names), len(class_names)), dtype=np.int32)
    np.add.at(cm, (y_true, y_pred), 1)

    cm_csv = exp_dir / "confusion_matrix.csv"
    np.savetxt(cm_csv, cm, delimiter=",", fmt="%d")

    cm_png = exp_dir / "confusion_matrix.png"
    save_confusion_png(cm, class_names, cm_png, f"Confusion Matrix - {cfg.name}")

    metrics = {
        "experiment": cfg.name,
        "aug_level": cfg.aug_level,
        "use_augmentation": cfg.use_augmentation,
        "rotation": cfg.aug_params["rotation"],
        "zoom": cfg.aug_params["zoom"],
        "translation": cfg.aug_params["translation"],
        "contrast": cfg.aug_params["contrast"],
        "brightness": cfg.aug_params["brightness"],
        "use_batchnorm": cfg.use_batchnorm,
        "dropout_rate": cfg.dropout_rate,
        "use_l2": cfg.use_l2,
        "l2_value": cfg.l2_value,
        "initial_lr": cfg.initial_lr,
        "epochs_ran": len(hist.get("loss", [])),
        "best_val_accuracy": float(np.max(hist.get("val_accuracy", [0.0]))),
        "best_val_loss": float(np.min(hist.get("val_loss", [np.inf]))),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "macro_f1": macro_f1_from_cm(cm),
        "checkpoint": str(ckpt),
        "training_curves_png": str(curve_png),
        "confusion_matrix_png": str(cm_png),
        "confusion_matrix_csv": str(cm_csv),
    }

    with (exp_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def build_comparison_html(df: pd.DataFrame, out_dir: Path) -> Path:
    if df.empty:
        raise ValueError("No hay filas para construir la comparativa.")

    df = df.sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    best_name = str(df.iloc[0]["experiment"])

    rows = []
    for _, r in df.iterrows():
        exp = str(r["experiment"])
        curves_rel = f"{exp}/training_curves.png"
        cm_rel = f"{exp}/confusion_matrix.png"
        style = "background:#e8f7e8;" if exp == best_name else ""

        rows.append(
            f"""
            <tr style="{style}">
              <td><b>{exp}</b><br/>nivel={int(r['aug_level'])}</td>
              <td>{r['best_val_accuracy']*100:.2f}%</td>
              <td>{r['test_accuracy']*100:.2f}%</td>
              <td>{r['macro_f1']:.4f}</td>
              <td>{r['test_loss']:.4f}</td>
              <td><img src="{curves_rel}" width="420"/></td>
              <td><img src="{cm_rel}" width="320"/></td>
            </tr>
            """.strip()
        )

    html = f"""
    <html>
    <head>
      <meta charset="utf-8" />
      <title>Comparativa Augmentation 1..10</title>
    </head>
    <body>
      <h2>Scratch Opt · Comparativa niveles de data augmentation (1..10)</h2>
      <p><b>Mejor experimento por test_accuracy:</b> {best_name}</p>
      <table border="1" cellspacing="0" cellpadding="6" style="border-collapse:collapse; text-align:center; width:100%;">
        <thead>
          <tr>
            <th>Experimento</th>
            <th>Best Val Acc</th>
            <th>Test Acc</th>
            <th>Macro F1</th>
            <th>Test Loss</th>
            <th>Curvas</th>
            <th>Matriz de confusion</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
    </body>
    </html>
    """.strip()

    out_path = out_dir / "comparison_table.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


def build_configs(levels: List[int]) -> List[ExperimentConfig]:
    configs = []
    for level in levels:
        params = aug_params_from_level(level)
        configs.append(
            ExperimentConfig(
                name=f"exp_opt_aug_{level:02d}",
                aug_level=level,
                aug_params=params,
            )
        )
    return configs


def build_aug_only_configs(levels: List[int], epochs: int) -> List[ExperimentConfig]:
    configs = []
    for level in levels:
        configs.append(
            ExperimentConfig(
                name=f"exp_aug_only_{level:02d}",
                aug_level=level,
                aug_params=aug_params_from_level(level),
                use_augmentation=True,
                use_batchnorm=False,
                dropout_rate=0.0,
                use_l2=False,
                initial_lr=1e-4,
                epochs=epochs,
            )
        )
    return configs


def build_bn_ablation_configs(epochs: int) -> List[ExperimentConfig]:
    no_aug = {"rotation": 0.0, "zoom": 0.0, "translation": 0.0, "contrast": 0.0, "brightness": 0.0}
    return [
        ExperimentConfig(
            name="exp_noaug_nobn",
            aug_level=0,
            aug_params=no_aug,
            use_augmentation=False,
            use_batchnorm=False,
            dropout_rate=0.0,
            use_l2=False,
            initial_lr=1e-4,
            epochs=epochs,
        ),
        ExperimentConfig(
            name="exp_noaug_bn",
            aug_level=0,
            aug_params=no_aug,
            use_augmentation=False,
            use_batchnorm=True,
            dropout_rate=0.0,
            use_l2=False,
            initial_lr=1e-4,
            epochs=epochs,
        ),
    ]


def build_l2_ablation_configs(best_use_bn: bool, epochs: int, l2_value: float) -> List[ExperimentConfig]:
    no_aug = {"rotation": 0.0, "zoom": 0.0, "translation": 0.0, "contrast": 0.0, "brightness": 0.0}
    bn_tag = "bn" if best_use_bn else "nobn"
    return [
        ExperimentConfig(
            name=f"exp_noaug_{bn_tag}_nol2",
            aug_level=0,
            aug_params=no_aug,
            use_augmentation=False,
            use_batchnorm=best_use_bn,
            dropout_rate=0.0,
            use_l2=False,
            l2_value=l2_value,
            initial_lr=1e-4,
            epochs=epochs,
        ),
        ExperimentConfig(
            name=f"exp_noaug_{bn_tag}_l2",
            aug_level=0,
            aug_params=no_aug,
            use_augmentation=False,
            use_batchnorm=best_use_bn,
            dropout_rate=0.0,
            use_l2=True,
            l2_value=l2_value,
            initial_lr=1e-4,
            epochs=epochs,
        ),
    ]


def build_dropout_ablation_configs(
    best_use_bn: bool,
    best_use_l2: bool,
    epochs: int,
    l2_value: float,
    dropout_value: float,
) -> List[ExperimentConfig]:
    no_aug = {"rotation": 0.0, "zoom": 0.0, "translation": 0.0, "contrast": 0.0, "brightness": 0.0}
    bn_tag = "bn" if best_use_bn else "nobn"
    l2_tag = "l2" if best_use_l2 else "nol2"
    return [
        ExperimentConfig(
            name=f"exp_noaug_{bn_tag}_{l2_tag}_nodrop",
            aug_level=0,
            aug_params=no_aug,
            use_augmentation=False,
            use_batchnorm=best_use_bn,
            dropout_rate=0.0,
            use_l2=best_use_l2,
            l2_value=l2_value,
            initial_lr=1e-4,
            epochs=epochs,
        ),
        ExperimentConfig(
            name=f"exp_noaug_{bn_tag}_{l2_tag}_drop",
            aug_level=0,
            aug_params=no_aug,
            use_augmentation=False,
            use_batchnorm=best_use_bn,
            dropout_rate=dropout_value,
            use_l2=best_use_l2,
            l2_value=l2_value,
            initial_lr=1e-4,
            epochs=epochs,
        ),
    ]


def build_combo_config(
    best_aug_level: int,
    best_use_bn: bool,
    best_use_l2: bool,
    best_dropout_rate: float,
    epochs: int,
    l2_value: float,
) -> ExperimentConfig:
    drop_tag = "drop" if best_dropout_rate > 0 else "nodrop"
    return ExperimentConfig(
        name=(
            f"exp_combo_best_aug{best_aug_level:02d}_"
            f"{'bn' if best_use_bn else 'nobn'}_"
            f"{'l2' if best_use_l2 else 'nol2'}_{drop_tag}"
        ),
        aug_level=best_aug_level,
        aug_params=aug_params_from_level(best_aug_level),
        use_augmentation=True,
        use_batchnorm=best_use_bn,
        dropout_rate=best_dropout_rate,
        use_l2=best_use_l2,
        l2_value=l2_value,
        initial_lr=1e-4,
        epochs=epochs,
    )


def infer_phase(experiment_name: str) -> str:
    if experiment_name.startswith("exp_aug_only_"):
        return "phase1_aug_only"
    if experiment_name in {"exp_noaug_nobn", "exp_noaug_bn"}:
        return "phase2_bn_ablation"
    if experiment_name.startswith("exp_noaug_") and ("_drop" in experiment_name or "_nodrop" in experiment_name):
        return "phase4_dropout_ablation"
    if experiment_name.startswith("exp_noaug_") and ("_l2" in experiment_name or "_nol2" in experiment_name):
        return "phase3_l2_ablation"
    if experiment_name.startswith("exp_combo_best_"):
        return "phase5_final_combo"
    return "other"


def dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for row in df.itertuples(index=False, name=None):
        vals = []
        for v in row:
            if isinstance(v, float):
                vals.append(f"{v:.6f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimizacion de data augmentation (niveles 1..10)")
    parser.add_argument("--manifest", type=str, default="splits.csv", help="Ruta a splits.csv")
    parser.add_argument(
        "--levels",
        type=str,
        default="1,2,3,4,5,6,7,8,9,10",
        help="Lista de niveles separados por coma. Ej: 1,3,5,7,9",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Maximo de epocas por entrenamiento")
    parser.add_argument("--l2-value", type=float, default=1e-4, help="Valor de L2 para fase de ablation y combinacion final")
    parser.add_argument("--dropout-value", type=float, default=0.2, help="Valor de dropout para fase de ablation y combinacion final")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Modo rapido: mantiene fases completas, usa niveles 1,3,5,7,9 y reduce epocas a max(8, epochs//2).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="artifacts/scratch_opt_final_report",
        help="Directorio de salida para artefactos y resumen",
    )
    parser.add_argument(
        "--plan",
        type=str,
        default="full_academic",
        choices=["aug_only", "bn_ablation", "l2_ablation", "dropout_ablation", "full_academic"],
        help="aug_only: barrido augmentation; bn_ablation: BN vs no-BN; l2_ablation: L2 T/F; dropout_ablation: dropout T/F; full_academic: fases 1+2+3+4+combinacion final.",
    )
    parser.add_argument(
        "--l2-ablation-use-bn",
        type=str,
        default="true",
        choices=["true", "false"],
        help="Solo para plan l2_ablation: usar BN=true o BN=false.",
    )
    parser.add_argument(
        "--dropout-ablation-use-bn",
        type=str,
        default="true",
        choices=["true", "false"],
        help="Solo para plan dropout_ablation: usar BN=true o BN=false.",
    )
    parser.add_argument(
        "--dropout-ablation-use-l2",
        type=str,
        default="true",
        choices=["true", "false"],
        help="Solo para plan dropout_ablation: usar L2=true o L2=false.",
    )
    args = parser.parse_args()

    set_global_seed(SEED)

    base_dir = Path(__file__).resolve().parent
    manifest_path = (base_dir / args.manifest).resolve()
    out_dir = (base_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    levels = sorted(set(levels))
    if args.fast:
        levels = [1, 3, 5, 7, 9]
        args.epochs = max(8, args.epochs // 2)

    for level in levels:
        if level < 1 or level > 10:
            raise ValueError("Todos los niveles deben estar en [1, 10]")

    print("TF:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("Manifest:", manifest_path)
    print("Out dir:", out_dir)
    print("Levels:", levels)
    print("Epochs:", args.epochs)
    print("Plan:", args.plan)
    print("L2 value:", args.l2_value)
    print("Dropout value:", args.dropout_value)
    print("Fast mode:", args.fast)
    if tqdm is None:
        print("Aviso: tqdm no instalada; se mostrara progreso clasico de Keras.")
    else:
        print("Progreso: barra por experimento y por epoca activada (tqdm).")

    train_ds, val_ds, test_ds, class_names = build_datasets_from_manifest(
        manifest_path=manifest_path,
        img_size=IMG_SIZE_SCRATCH,
        batch_size=BATCH_SIZE,
    )

    rows = []

    def _run_config_list(configs: List[ExperimentConfig], title: str) -> None:
        print("\n" + "#" * 80)
        print(title)
        iterator = tqdm(configs, desc="Experimentos", unit="exp") if tqdm is not None else configs
        for cfg in iterator:
            print("\n" + "=" * 80)
            print(
                f"Entrenando {cfg.name} | aug={cfg.use_augmentation} | bn={cfg.use_batchnorm} | "
                f"dropout={cfg.dropout_rate} | l2={cfg.use_l2} | level={cfg.aug_level}"
            )
            metrics = run_experiment(cfg, train_ds, val_ds, test_ds, class_names, out_dir)
            rows.append(metrics)
            if tqdm is not None:
                iterator.set_postfix({"last": cfg.name, "test_acc": f"{metrics['test_accuracy']:.4f}"})
            print(
                f"Finalizado {cfg.name} | best_val_acc={metrics['best_val_accuracy']:.4f} | "
                f"test_acc={metrics['test_accuracy']:.4f} | macro_f1={metrics['macro_f1']:.4f}"
            )

    if args.plan == "aug_only":
        _run_config_list(
            build_aug_only_configs(levels, args.epochs),
            "Fase 1: barrido de augmentation sin BN, sin dropout y sin L2",
        )
    elif args.plan == "bn_ablation":
        _run_config_list(
            build_bn_ablation_configs(args.epochs),
            "Fase 2: BN vs no-BN sin augmentation, sin dropout y sin L2",
        )
    elif args.plan == "l2_ablation":
        use_bn = args.l2_ablation_use_bn.lower() == "true"
        _run_config_list(
            build_l2_ablation_configs(use_bn, args.epochs, args.l2_value),
            f"Fase 3: L2 True/False sin augmentation y con BN={'True' if use_bn else 'False'}",
        )
    elif args.plan == "dropout_ablation":
        use_bn = args.dropout_ablation_use_bn.lower() == "true"
        use_l2 = args.dropout_ablation_use_l2.lower() == "true"
        _run_config_list(
            build_dropout_ablation_configs(use_bn, use_l2, args.epochs, args.l2_value, args.dropout_value),
            f"Fase 4: dropout True/False sin augmentation, BN={'True' if use_bn else 'False'}, L2={'True' if use_l2 else 'False'}",
        )
    else:
        # Plan academico completo: 1) barrido AUG only, 2) BN ablation, 3) L2 ablation, 4) dropout ablation, 5) combinacion final
        aug_configs = build_aug_only_configs(levels, args.epochs)
        _run_config_list(
            aug_configs,
            "Fase 1: barrido de augmentation sin BN, sin dropout y sin L2",
        )

        df_aug = pd.DataFrame(rows)
        df_aug = df_aug[df_aug["experiment"].str.startswith("exp_aug_only_")]
        best_aug = int(df_aug.sort_values("test_accuracy", ascending=False).iloc[0]["aug_level"])
        print(f"Mejor nivel de augmentation (fase 1): {best_aug}")

        bn_configs = build_bn_ablation_configs(args.epochs)
        _run_config_list(
            bn_configs,
            "Fase 2: BN vs no-BN sin augmentation, sin dropout y sin L2",
        )

        df_bn = pd.DataFrame(rows)
        df_bn = df_bn[df_bn["experiment"].isin(["exp_noaug_nobn", "exp_noaug_bn"])]
        best_bn_exp = df_bn.sort_values("test_accuracy", ascending=False).iloc[0]["experiment"]
        best_use_bn = bool(best_bn_exp == "exp_noaug_bn")
        print(f"Mejor opcion BN sin augmentation (fase 2): {'BN' if best_use_bn else 'no-BN'}")

        l2_configs = build_l2_ablation_configs(best_use_bn, args.epochs, args.l2_value)
        _run_config_list(
            l2_configs,
            "Fase 3: L2 True/False sin augmentation y con mejor BN de fase 2",
        )

        l2_names = {cfg.name for cfg in l2_configs}
        df_l2 = pd.DataFrame(rows)
        df_l2 = df_l2[df_l2["experiment"].isin(l2_names)]
        best_l2_exp = df_l2.sort_values("test_accuracy", ascending=False).iloc[0]["experiment"]
        best_use_l2 = bool(best_l2_exp.endswith("_l2"))
        print(f"Mejor opcion L2 sin augmentation (fase 3): {'L2=True' if best_use_l2 else 'L2=False'}")

        dropout_configs = build_dropout_ablation_configs(best_use_bn, best_use_l2, args.epochs, args.l2_value, args.dropout_value)
        _run_config_list(
            dropout_configs,
            "Fase 4: dropout True/False sin augmentation y con mejor BN+L2",
        )

        drop_names = {cfg.name for cfg in dropout_configs}
        df_drop = pd.DataFrame(rows)
        df_drop = df_drop[df_drop["experiment"].isin(drop_names)]
        best_drop_exp = df_drop.sort_values("test_accuracy", ascending=False).iloc[0]["experiment"]
        best_dropout_rate = args.dropout_value if best_drop_exp.endswith("_drop") else 0.0
        print(f"Mejor opcion dropout sin augmentation (fase 4): {'dropout>0' if best_dropout_rate > 0 else 'dropout=0'}")

        combo_cfg = build_combo_config(best_aug, best_use_bn, best_use_l2, best_dropout_rate, args.epochs, args.l2_value)
        _run_config_list(
            [combo_cfg],
            "Fase 5: combinacion final de mejores configuraciones",
        )

    summary_df = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    summary_df["phase"] = summary_df["experiment"].map(infer_phase)

    summary_csv = out_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_csv, index=False)

    with (out_dir / "summary_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary_df.to_dict(orient="records"), f, indent=2)

    phase_sorted = summary_df.sort_values(["phase", "test_accuracy"], ascending=[True, False]).reset_index(drop=True)
    phase_csv = out_dir / "summary_by_phase.csv"
    phase_sorted.to_csv(phase_csv, index=False)

    phase_best = (
        phase_sorted.groupby("phase", as_index=False)
        .first()[["phase", "experiment", "aug_level", "use_batchnorm", "use_l2", "test_accuracy", "macro_f1", "test_loss"]]
        .sort_values("phase")
        .reset_index(drop=True)
    )
    phase_best_csv = out_dir / "phase_best_configs.csv"
    phase_best.to_csv(phase_best_csv, index=False)

    comparison_md = out_dir / "comparison_table.md"
    comparison_md.write_text(dataframe_to_markdown_table(summary_df), encoding="utf-8")

    html_path = build_comparison_html(summary_df, out_dir)

    best = summary_df.iloc[0]
    print("\n" + "#" * 80)
    print("Mejor configuracion encontrada:")
    print(best[["experiment", "aug_level", "test_accuracy", "macro_f1", "test_loss"]].to_dict())
    print("Resumen CSV:", summary_csv)
    print("Resumen por fase CSV:", phase_csv)
    print("Mejores por fase CSV:", phase_best_csv)
    print("Tabla Markdown:", comparison_md)
    print("Comparativa visual HTML:", html_path)


if __name__ == "__main__":
    main()
