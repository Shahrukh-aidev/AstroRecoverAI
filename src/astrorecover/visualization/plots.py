"""Plot helpers for demo outputs and experiment inspection."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def save_comparison(original: np.ndarray, received: np.ndarray, recovered: np.ndarray,
                    missing_mask: np.ndarray, output_path: str | Path) -> None:
    """Save a compact comparison of the original, received and recovered image."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    panels = [(original, "Original"), (received, "Received / missing filled with 0"),
              (recovered, "After requested retransmission"), (missing_mask, "Missing tile mask")]
    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image, cmap="gray" if np.asarray(image).ndim == 2 else None)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
