import hashlib
from pathlib import Path
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mnist.npz"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def load_raw_mnist():
    """Загрузить официальный MNIST и вернуть распрямленные uint8-изображения."""
    # При отсутствии локального файла скачиваем проверенную копию датасета.
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        temporary = DATA.with_suffix(".download")
        urllib.request.urlretrieve(MNIST_URL, temporary)
        temporary.replace(DATA)
    # Проверяем SHA-256, чтобы случайный поврежденный файл не попал в эксперимент.
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != MNIST_SHA256:
        raise ValueError(f"MNIST checksum mismatch: {DATA}")
    # Загружаем официальные train и test части и распрямляем изображения.
    with np.load(DATA, allow_pickle=False) as data:
        return (
            data["x_train"].reshape(-1, 784),
            data["y_train"].astype(int),
            data["x_test"].reshape(-1, 784),
            data["y_test"].astype(int),
        )


def load_mnist():
    """Вернуть 50k train, 10k validation и 10k test с пикселями в [0, 1]."""
    # Делим официальную обучающую часть стратифицированно.
    x, y, xt, yt = load_raw_mnist()
    x = x.astype(np.float32) / 255.0
    xtr, xv, ytr, yv = train_test_split(x, y, test_size=10000, random_state=42, stratify=y)
    return xtr, ytr, xv, yv, xt.astype(np.float32) / 255.0, yt


def plot_embedding(embedding, labels, title=""):
    # Показываем двумерные признаки t-SNE с цветом по классу цифры.
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    points = ax.scatter(*embedding.T, c=labels, cmap="tab10", s=12, alpha=0.75, vmin=-0.5, vmax=9.5)
    fig.colorbar(points, ax=ax, ticks=range(10), label="Цифра")
    ax.set(title=title, xlabel="t-SNE 1", ylabel="t-SNE 2")
    plt.show()
