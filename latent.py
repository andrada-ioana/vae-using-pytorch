import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from train import load_mnist, plot_losses, prepare_batch, train_vae
from vae import VAE

CLASS_COLORS = plt.get_cmap("tab10").colors


@torch.no_grad()
def encode(model, dataset):
    """
    Encodes a full dataset. Returns the posterior means, shape (N, latent_dim), and labels, shape (N,).
    The mean is the centre of q(z|x), so every image gets one fixed position in the latent space.
    """
    model.eval()
    device = next(model.parameters()).device
    x_raw, labels = dataset.tensors
    x_in, _ = prepare_batch(x_raw.to(device), model.distribution)
    means = model.encoder(x_in)[0]
    return means.cpu().numpy(), labels.numpy()


def draw_prior(ax, prior_mean, prior_cov, zorder=4):
    """Draws the 1 and 2 standard deviation contours of the Gaussian prior."""
    angles = np.linspace(0, 2 * np.pi, 200)
    circle = np.stack([np.cos(angles), np.sin(angles)])
    scale = np.linalg.cholesky(np.asarray(prior_cov, dtype=float))
    for r in (1, 2):
        x, y = np.asarray(prior_mean, dtype=float)[:, None] + r * scale @ circle
        ax.plot(x, y, color="black", lw=1, ls="--", zorder=zorder, label="prior (1 and 2 std)" if r == 1 else None)


def setup_axes(ax, means, title):
    # Equal scales on both axes, so that the shape of the latent space is not distorted
    pad = 0.04 * np.ptp(means, axis=0).max()
    (x_min, y_min), (x_max, y_max) = means.min(axis=0) - pad, means.max(axis=0) + pad
    ax.set(xlim=(x_min, x_max), ylim=(y_min, y_max), xlabel="$z_1$", ylabel="$z_2$", title=title)
    ax.set_aspect("equal")


def plot_latent_points(means, labels, title, save_path, prior_mean=(0, 0), prior_cov=((1, 0), (0, 1))):
    """Scatter plot of the latent vectors, colored by class."""
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    colors = np.array(CLASS_COLORS)[labels]
    ax.scatter(means[:, 0], means[:, 1], c=colors, s=5, alpha=0.5, linewidths=0)
    draw_prior(ax, prior_mean, prior_cov)
    for digit in range(10):
        ax.scatter([], [], color=CLASS_COLORS[digit], s=25, label=str(digit))

    setup_axes(ax, means, title)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def select_spread_out(means, min_dist):
    """Greedily picks points, in dataset order, that are at least min_dist apart (so images do not overlap)."""
    kept = []
    for i, m in enumerate(means):
        if not kept or np.abs(means[kept] - m).max(axis=1).min() >= min_dist:
            kept.append(i)
    return kept


def plot_latent_images(means, labels, images, title, save_path, prior_mean=(0, 0), prior_cov=((1, 0), (0, 1)),
                       images_per_axis=36):
    """
    The same scatter plot, with the points replaced by the original greyscale images.
    The ink takes the class color and the background is transparent. Returns the number of images drawn.
    """
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    size = np.ptp(means, axis=0).max() / images_per_axis
    kept = select_spread_out(means, size)

    for i in kept:
        rgba = np.empty((28, 28, 4))
        rgba[..., :3] = to_rgb(CLASS_COLORS[labels[i]])
        rgba[..., 3] = images[i].squeeze() / 255.0
        x, y = means[i]
        ax.imshow(rgba, extent=(x - size / 2, x + size / 2, y - size / 2, y + size / 2), zorder=3)

    draw_prior(ax, prior_mean, prior_cov, zorder=2)  # behind the digits
    setup_axes(ax, means, title)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return len(kept)


def run_q8(seeds=(0, 1, 2), epochs=50, hidden_dim=256):
    """Trains the 2D VAE once per seed. The figures always show the first seed."""
    train_set, val_set = load_mnist()
    final_losses = []
    for seed in seeds:
        torch.manual_seed(seed)
        print(f"=== Q8: bernoulli VAE (latent_dim=2, hidden_dim={hidden_dim}, batch_size=128, lr=1e-03, "
              f"epochs={epochs}, seed={seed}) ===")
        model = VAE(latent_dim=2, hidden_dim=hidden_dim, distribution="bernoulli")
        train_losses, val_losses = train_vae(model, train_set, val_set, epochs=epochs)
        final_losses.append(val_losses[-1])

        if seed == seeds[0]:
            means, labels = encode(model, val_set)
            images = val_set.tensors[0].numpy()
            plot_losses(train_losses, val_losses, "Q8 VAE with 2D latent space", "figures/q8_loss.png")
            plot_latent_points(means, labels, "Q8: latent space, standard normal prior", "figures/q8_latent_points.png")
            n = plot_latent_images(means, labels, images, "Q8: latent space, standard normal prior",
                                   "figures/q8_latent_images.png")
            print(f"Plotted {len(means)} points and {n} images (seed {seed})")

    print(f"Q8 final Val -ELBO over seeds {tuple(seeds)}: mean {np.mean(final_losses):.2f}, "
          f"min {min(final_losses):.2f}, max {max(final_losses):.2f}")


if __name__ == "__main__":
    run_q8()
