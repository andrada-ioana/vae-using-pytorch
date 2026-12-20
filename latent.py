import os
from contextlib import redirect_stdout

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from torch.distributions import MultivariateNormal, kl_divergence
from torch.utils.data import DataLoader

from train import evaluate, load_mnist, plot_losses, prepare_batch, train_vae
from vae import VAE, kl

CLASS_COLORS = plt.get_cmap("tab10").colors

# Priors on the 2D latent space: (mean, covariance)
STANDARD_PRIOR = ([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
GAUSSIAN_PRIOR = ([2.0, -1.0], [[4.0, 1.6], [1.6, 1.0]])  # std 2 and 1, correlation 0.8


# ---------------------------------------------------------------- Question 9: model

def sample_full(mean, scale):
    """
    Reparametrization trick for N(mean, scale @ scale^T): z = mean + scale @ eps, with eps ~ N(0, I).
    mean: (batch_size, d), scale: lower triangular, (batch_size, d, d) or (d, d).
    """
    eps = torch.randn_like(mean)
    return mean + (scale @ eps.unsqueeze(-1)).squeeze(-1)


def kl_full(mean, scale, prior_mean, prior_scale):
    """
    KL(N(mean, scale @ scale^T) || N(prior_mean, prior_scale @ prior_scale^T)), shape (batch_size,).
    Both scales are lower triangular, so ln det(S) = 2 * sum(ln diag(scale)).
    """
    prior_scale_inv = torch.linalg.inv(prior_scale)
    trace = (prior_scale_inv @ scale).pow(2).sum(dim=(1, 2))                    # tr(Sp^-1 Sq)
    distance = ((mean - prior_mean) @ prior_scale_inv.T).pow(2).sum(dim=1)      # (m - mp)^T Sp^-1 (m - mp)
    log_det_q = 2 * scale.diagonal(dim1=-2, dim2=-1).log().sum(dim=1)
    log_det_p = 2 * prior_scale.diagonal().log().sum()
    return 0.5 * (trace + distance - mean.size(1) + log_det_p - log_det_q)


class GaussianPriorVAE(VAE):
    """
    2D VAE with prior p(z) = N(prior_mean, prior_cov) and a posterior q(z|x) with a full covariance matrix.
    One extra encoder output, the tilt t, gives the posterior scale L = [[s1, 0], [t * s1, s2]].
    """
    def __init__(self, prior_mean, prior_cov, hidden_dim=256):
        super().__init__(latent_dim=2, hidden_dim=hidden_dim, distribution="bernoulli")
        self.fc_tilt = nn.Linear(hidden_dim, 1)
        self.register_buffer("prior_mean", torch.tensor(prior_mean))
        self.register_buffer("prior_scale", torch.linalg.cholesky(torch.tensor(prior_cov)))

    def posterior(self, x):
        h = self.encoder.net(x.flatten(start_dim=1))
        mean, std, tilt = self.encoder.fc_mean(h), torch.exp(0.5 * self.encoder.fc_log_var(h)), self.fc_tilt(h)
        row1 = torch.stack([std[:, 0], torch.zeros_like(std[:, 0])], dim=1)
        row2 = torch.stack([tilt[:, 0] * std[:, 0], std[:, 1]], dim=1)
        return mean, torch.stack([row1, row2], dim=1)

    def forward(self, x):
        """Like VAE.forward, but returns the scale matrix L instead of log_var."""
        mean, scale = self.posterior(x)
        z = sample_full(mean, scale)
        return self._make_distribution(self.decoder(z)), mean, scale

    def kl(self, mean, scale):
        """Passed to train_vae as kl_fn."""
        return kl_full(mean, scale, self.prior_mean, self.prior_scale)

    @torch.no_grad()
    def sample(self, num_samples=16, device=None):
        """Draws z from the Gaussian prior, not from N(0, I), and samples images. Always runs on the model's device."""
        z = sample_full(self.prior_mean.expand(num_samples, -1), self.prior_scale)
        return self._make_distribution(self.decoder(z)).sample()


@torch.no_grad()
def change_prior(model, prior_mean, prior_cov):
    """
    Rewrites a model with prior N(0, I) as an equivalent model with prior N(prior_mean, prior_cov), without
    training. Every z moves to prior_mean + Lp @ z. Linear layers can absorb this, so the ELBO stays the same.
    """
    new = GaussianPriorVAE(prior_mean, prior_cov).to(model.prior_mean.device)
    m, Lp = new.prior_mean, new.prior_scale
    new.load_state_dict({**model.state_dict(), "prior_mean": m, "prior_scale": Lp})
    a, b, c = Lp[0, 0], Lp[1, 0], Lp[1, 1]

    new.encoder.fc_mean.weight.copy_(Lp @ model.encoder.fc_mean.weight)
    new.encoder.fc_mean.bias.copy_(Lp @ model.encoder.fc_mean.bias + m)
    new.encoder.fc_log_var.bias.add_(2 * torch.stack([a, c]).log())
    new.fc_tilt.weight.mul_(c / a)
    new.fc_tilt.bias.copy_((b + c * model.fc_tilt.bias) / a)
    new.decoder.net[0].weight.copy_(model.decoder.net[0].weight @ torch.linalg.inv(Lp))
    new.decoder.net[0].bias.copy_(model.decoder.net[0].bias - new.decoder.net[0].weight @ m)
    return new


def test_q9():
    torch.manual_seed(0)
    model = GaussianPriorVAE(*GAUSSIAN_PRIOR)
    round_model = GaussianPriorVAE(*STANDARD_PRIOR)
    x = torch.rand(64, 1, 28, 28)

    # KL matches PyTorch, for random means, scales and tilts
    mean, log_var, tilt = 2 * torch.randn(1000, 2), torch.randn(1000, 2), torch.randn(1000)
    scale = torch.diag_embed(torch.exp(0.5 * log_var))
    no_tilt = scale.clone()
    scale[:, 1, 0] = tilt * scale[:, 0, 0]
    prior = MultivariateNormal(model.prior_mean, scale_tril=model.prior_scale)
    ref = kl_divergence(MultivariateNormal(mean, scale_tril=scale), prior)
    assert torch.allclose(model.kl(mean, scale), ref, rtol=1e-4, atol=1e-4)

    # With a standard normal prior and no tilt, we get back the KL of question 4
    assert torch.allclose(round_model.kl(mean, no_tilt), kl(mean, log_var), rtol=1e-4, atol=1e-4)

    # Samples have the requested mean and covariance
    z = sample_full(model.prior_mean.expand(1_000_000, -1), model.prior_scale)
    assert torch.allclose(z.mean(dim=0), torch.tensor(GAUSSIAN_PRIOR[0]), atol=0.02)
    assert torch.allclose(z.T.cov(), torch.tensor(GAUSSIAN_PRIOR[1]), atol=0.02)

    # The posterior scale is [[s1, 0], [t * s1, s2]], with s = exp(0.5 * log_var)
    mean, scale = model.posterior(x)
    std, tilt = torch.exp(0.5 * model.encoder(x)[1]), model.fc_tilt(model.encoder.net(x.flatten(start_dim=1)))
    assert torch.allclose(scale.diagonal(dim1=1, dim2=2), std)
    assert torch.allclose(scale[:, 1, 0], tilt[:, 0] * std[:, 0]) and (scale[:, 0, 1] == 0).all()

    # Changing the prior of a model by hand changes neither the KL nor the output (same noise for both)
    outputs = []
    for m in (round_model, change_prior(round_model, *GAUSSIAN_PRIOR)):
        torch.manual_seed(0)
        x_dist, mean, scale = m(x)
        outputs.append((x_dist.probs, m.kl(mean, scale)))
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-4) for a, b in zip(*outputs))

    # sample() feeds the decoder with z from the Gaussian prior, and returns binary images
    decoder_inputs = []
    hook = model.decoder.register_forward_pre_hook(lambda _, args: decoder_inputs.append(args[0]))
    images = model.sample(20_000)
    hook.remove()
    assert images.shape == (20_000, 1, 28, 28) and set(images.unique().tolist()) <= {0.0, 1.0}
    assert torch.allclose(decoder_inputs[0].mean(dim=0), torch.tensor(GAUSSIAN_PRIOR[0]), atol=0.1)
    assert torch.allclose(decoder_inputs[0].T.cov(), torch.tensor(GAUSSIAN_PRIOR[1]), atol=0.15)

    # Gradients reach all parameters
    x_dist, mean, scale = model(x)
    (model.kl(mean, scale).mean() - x_dist.log_prob((x > 0.5).float()).sum(dim=(1, 2, 3)).mean()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    print("Q9 checks passed: KL vs PyTorch, KL vs question 4, sample moments, posterior scale, changing the prior, "
          "sample(), gradients")


# ---------------------------------------------------------------- Questions 8 and 9: plots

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


def draw_prior(ax, prior, zorder=4):
    """Draws the 1 and 2 standard deviation contours of the Gaussian prior."""
    mean, cov = np.array(prior[0]), np.array(prior[1])
    angles = np.linspace(0, 2 * np.pi, 200)
    circle = np.stack([np.cos(angles), np.sin(angles)])
    for r in (1, 2):
        x, y = mean[:, None] + r * np.linalg.cholesky(cov) @ circle
        ax.plot(x, y, color="black", lw=1, ls="--", zorder=zorder, label="prior (1 and 2 std)" if r == 1 else None)


def limits(means):
    """Axis limits (x_min, x_max), (y_min, y_max) that show all points."""
    pad = 0.04 * np.ptp(means, axis=0).max()
    (x_min, y_min), (x_max, y_max) = means.min(axis=0) - pad, means.max(axis=0) + pad
    return (x_min, x_max), (y_min, y_max)


def setup_axes(ax, xlim, ylim, title):
    # Equal scales on both axes, so that the shape of the latent space is not distorted
    ax.set(xlim=xlim, ylim=ylim, xlabel="$z_1$", ylabel="$z_2$", title=title)
    ax.set_aspect("equal")


def draw_points(ax, means, labels, prior):
    ax.scatter(means[:, 0], means[:, 1], c=np.array(CLASS_COLORS)[labels], s=5, alpha=0.5, linewidths=0)
    draw_prior(ax, prior)


def add_legend(ax):
    for digit in range(10):
        ax.scatter([], [], color=CLASS_COLORS[digit], s=25, label=str(digit))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)


def plot_latent_points(means, labels, prior, title, save_path):
    """Scatter plot of the latent vectors, colored by class."""
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    draw_points(ax, means, labels, prior)
    setup_axes(ax, *limits(means), title)
    add_legend(ax)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(results, save_path):
    """Scatter plots side by side, at the same scale. results: list of (means, labels, prior, title)."""
    xlims, ylims = zip(*[limits(means) for means, _, _, _ in results])
    ylim = (min(y[0] for y in ylims), max(y[1] for y in ylims))
    widths = [x[1] - x[0] for x in xlims]
    inches = 12 / sum(widths)
    fig, axes = plt.subplots(1, len(results), figsize=(12 + 1.5, inches * (ylim[1] - ylim[0]) + 0.8),
                             gridspec_kw={"width_ratios": widths, "wspace": 0.12})
    for ax, xlim, (means, labels, prior, title) in zip(axes, xlims, results):
        draw_points(ax, means, labels, prior)
        setup_axes(ax, xlim, ylim, title)
    add_legend(axes[-1])
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def select_spread_out(means, min_dist):
    """Greedily picks points, in dataset order, that are at least min_dist apart (so images do not overlap)."""
    kept = []
    for i, m in enumerate(means):
        if not kept or np.abs(means[kept] - m).max(axis=1).min() >= min_dist:
            kept.append(i)
    return kept


def plot_latent_images(means, labels, images, prior, title, save_path, xlim, ylim, images_per_axis=36):
    """
    The scatter plot with the points replaced by the original greyscale images, for points within the limits.
    The ink takes the class color and the background is transparent. Returns the number of images drawn.
    """
    width, height = xlim[1] - xlim[0], ylim[1] - ylim[0]
    size = max(width, height) / images_per_axis
    inside = np.flatnonzero((means[:, 0] > xlim[0] + size / 2) & (means[:, 0] < xlim[1] - size / 2)
                            & (means[:, 1] > ylim[0] + size / 2) & (means[:, 1] < ylim[1] - size / 2))
    kept = inside[select_spread_out(means[inside], size)]

    fig, ax = plt.subplots(figsize=(6.5 * width / max(width, height), 6.5 * height / max(width, height)))
    for i in kept:
        rgba = np.empty((28, 28, 4))
        rgba[..., :3] = to_rgb(CLASS_COLORS[labels[i]])
        rgba[..., 3] = images[i].squeeze() / 255.0
        x, y = means[i]
        ax.imshow(rgba, extent=(x - size / 2, x + size / 2, y - size / 2, y + size / 2), zorder=3)
    draw_prior(ax, prior, zorder=2)  # behind the digits
    setup_axes(ax, xlim, ylim, title)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return len(kept)


def plot_all(model, val_set, prior, title, name):
    """Makes the scatter plot and both image plots. Returns the means and labels."""
    means, labels = encode(model, val_set)
    images = val_set.tensors[0].numpy()
    plot_latent_points(means, labels, prior, title, f"figures/{name}_latent_points.png")

    # The centre is crowded, so most images there are skipped in the full plot: also zoom in on it
    mean, std = np.array(prior[0]), np.sqrt(np.diag(prior[1]))
    zoom = [(mean[i] - 1.6 * std[i], mean[i] + 1.6 * std[i]) for i in (0, 1)]
    n_full = plot_latent_images(means, labels, images, prior, title, f"figures/{name}_latent_images.png",
                                *limits(means))
    n_zoom = plot_latent_images(means, labels, images, prior, f"{title} (centre)",
                                f"figures/{name}_latent_images_centre.png", *zoom, images_per_axis=30)
    print(f"Plotted {len(means)} points, {n_full} images, and {n_zoom} images in the centre")
    return means, labels


# ---------------------------------------------------------------- Questions 8 and 9: experiments

@torch.no_grad()
def latent_statistics(model, val_set):
    """Mean, standard deviation and correlation of one posterior sample z per validation image."""
    device = next(model.parameters()).device
    x_in, _ = prepare_batch(val_set.tensors[0].to(device), model.distribution)
    z = sample_full(*model.posterior(x_in)).cpu()
    cov = z.T.cov()
    std = cov.diagonal().sqrt()
    return z.mean(dim=0), std, cov[0, 1] / (std[0] * std[1])


def train_seeds(name, make_model, train_set, val_set, seeds, epochs):
    """Trains one model per seed. Returns the models and the loss curves."""
    models, curves = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        print(f"=== {name}: bernoulli VAE (latent_dim=2, hidden_dim=256, batch_size=128, lr=1e-03, "
              f"epochs={epochs}, seed={seed}) ===")
        model = make_model()
        kl_fn = model.kl if isinstance(model, GaussianPriorVAE) else kl
        curves.append(train_vae(model, train_set, val_set, epochs=epochs, kl_fn=kl_fn))
        models.append(model)
    final = [val_losses[-1] for _, val_losses in curves]
    print(f"{name} final Val -ELBO over seeds {tuple(seeds)}: mean {np.mean(final):.2f}, "
          f"min {min(final):.2f}, max {max(final):.2f}")
    return models, curves


def run_q8(train_set, val_set, seeds=(0, 1, 2), epochs=50):
    """Standard normal prior. The figures always show the first seed."""
    models, curves = train_seeds("Q8", lambda: VAE(latent_dim=2), train_set, val_set, seeds, epochs)
    plot_losses(*curves[0], "Q8 VAE with 2D latent space", "figures/q8_loss.png")
    return plot_all(models[0], val_set, STANDARD_PRIOR, "Q8: standard normal prior", "q8")


def run_q9(train_set, val_set, q8_points, seeds=(0, 1, 2), epochs=50):
    """
    Gaussian prior with full covariance, and a control with the same model but a standard normal prior,
    so that the effect of the prior is separated from the effect of the tilt.
    """
    test_q9()
    control, _ = train_seeds("Q9 control (standard normal prior)", lambda: GaussianPriorVAE(*STANDARD_PRIOR),
                             train_set, val_set, seeds, epochs)
    models, curves = train_seeds("Q9 (Gaussian prior)", lambda: GaussianPriorVAE(*GAUSSIAN_PRIOR),
                                 train_set, val_set, seeds, epochs)

    for name, group in (("control", control), ("Gaussian prior", models)):
        for seed, model in zip(seeds, group):
            mean, std, corr = latent_statistics(model, val_set)
            print(f"Latent samples, {name}, seed {seed}: mean ({mean[0]:.2f}, {mean[1]:.2f}), "
                  f"std ({std[0]:.2f}, {std[1]:.2f}), correlation {corr:.2f}")

    # A trained control model, rewritten for the Gaussian prior, has the same loss (same noise for both)
    loader = DataLoader(val_set, batch_size=512)
    device = next(control[0].parameters()).device
    for name, model in (("control model", control[0]), ("rewritten model", change_prior(control[0], *GAUSSIAN_PRIOR))):
        torch.manual_seed(0)
        print(f"Val -ELBO of the {name}: {evaluate(model, loader, device, kl_fn=model.kl):.4f}")

    plot_losses(*curves[0], "Q9 VAE with Gaussian prior", "figures/q9_loss.png")
    means, labels = plot_all(models[0], val_set, GAUSSIAN_PRIOR, "Q9: multivariate Gaussian prior", "q9")
    plot_comparison([(*q8_points, STANDARD_PRIOR, "Q8: standard normal prior"),
                     (means, labels, GAUSSIAN_PRIOR, "Q9: multivariate Gaussian prior")], "figures/q9_comparison.png")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    data = load_mnist()
    with open("results_q8.txt", "w") as f, redirect_stdout(f):
        points = run_q8(*data)
    with open("results_q9.txt", "w") as f, redirect_stdout(f):
        run_q9(*data, points)
