import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST

from helpers_4a import log_bernoulli, log_categorical
from vae import VAE, kl


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load_mnist(root="data", val_size=10_000, seed=0):
    """
    Returns (train, val) TensorDatasets of raw MNIST pixels (uint8, shape (N, 1, 28, 28))
    and labels. The last val_size images of a fixed shuffle of the training set are
    used for validation.
    """
    data = MNIST(root, train=True, download=True)
    x = data.data.unsqueeze(1)  # (60000, 1, 28, 28), uint8 in {0, ..., 255}
    y = data.targets

    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    x, y = x[perm], y[perm]
    return TensorDataset(x[:-val_size], y[:-val_size]), TensorDataset(x[-val_size:], y[-val_size:])


def prepare_batch(x_raw, distribution):
    """
    Turns a batch of raw uint8 pixels into (encoder input, target):
      - bernoulli:   binarized pixels in {0, 1} for both
      - categorical: input scaled to [0, 1], target the integer greyscale values
    """
    if distribution == "bernoulli":
        x = (x_raw.float() / 255.0 > 0.5).float()
        return x, x
    return x_raw.float() / 255.0, x_raw.long()


def elbo_loss(model, x_in, target, kl_fn=kl):
    """
    Negative ELBO, averaged over the batch.
    Both ELBO terms are computed per example with shape (batch_size,), combined with
    the batch dimension intact, and only averaged over the batch as the last step.
    Returns (loss, mean reconstruction log-likelihood, mean KL).
    """
    x_dist, mean, log_var = model(x_in)

    # Reconstruction term E_q[log p(x|z)] (single-sample estimate), shape (batch_size,)
    if model.distribution == "bernoulli":
        recon = log_bernoulli(target, x_dist.probs, reduction="sum", dim=(1, 2, 3))
    else:
        recon = log_categorical(target, x_dist.probs, num_classes=256, reduction="sum", dim=(1, 2, 3, 4))

    # KL(q(z|x) || p(z)), shape (batch_size,)
    kl_term = kl_fn(mean, log_var)

    neg_elbo = -(recon - kl_term)  # (batch_size,)
    return neg_elbo.mean(), recon.mean(), kl_term.mean()


@torch.no_grad()
def evaluate(model, loader, device, kl_fn=kl):
    model.eval()
    total, n = 0.0, 0
    for x_raw, _ in loader:
        x_in, target = prepare_batch(x_raw.to(device), model.distribution)
        loss, _, _ = elbo_loss(model, x_in, target, kl_fn)
        total += loss.item() * len(x_raw)
        n += len(x_raw)
    return total / n


def train_vae(model, train_set, val_set, epochs=30, batch_size=128, lr=1e-3, kl_fn=kl, verbose=True):
    """
    Trains the VAE with Adam on the negative ELBO.
    Returns per-epoch train and validation losses (negative ELBO in nats per image).
    """
    device = get_device()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=512)

    train_losses, val_losses = [], []
    for epoch in range(1, epochs + 1):
        model.train()
        total, total_recon, total_kl, n = 0.0, 0.0, 0.0, 0
        for x_raw, _ in train_loader:
            x_in, target = prepare_batch(x_raw.to(device), model.distribution)

            optimizer.zero_grad()
            loss, recon, kl_mean = elbo_loss(model, x_in, target, kl_fn)
            loss.backward()
            optimizer.step()

            total += loss.item() * len(x_raw)
            total_recon += recon.item() * len(x_raw)
            total_kl += kl_mean.item() * len(x_raw)
            n += len(x_raw)

        train_losses.append(total / n)
        val_losses.append(evaluate(model, val_loader, device, kl_fn))
        if verbose:
            print(f"Epoch {epoch:02d} | Train -ELBO: {train_losses[-1]:.2f} "
                  f"(recon {-total_recon / n:.2f}, KL {total_kl / n:.2f}) | Val -ELBO: {val_losses[-1]:.2f}", flush=True)

    return train_losses, val_losses


def plot_losses(train_losses, val_losses, title, save_path):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(5, 3.5))
    plt.plot(epochs, train_losses, label="train")
    plt.plot(epochs, val_losses, label="validation")
    plt.xlabel("epoch")
    plt.ylabel("negative ELBO (nats per image)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def image_means(model, probs):
    # Expected pixel value under the decoder distribution, scaled to [0, 1]
    if model.distribution == "bernoulli":
        return probs
    values = torch.arange(256, device=probs.device, dtype=probs.dtype)
    return (probs * values).sum(dim=-1) / 255.0


@torch.no_grad()
def plot_reconstructions(model, val_set, title, save_path, n=10):
    model.eval()
    device = next(model.parameters()).device
    x_raw = val_set.tensors[0][:n].to(device)
    x_in, _ = prepare_batch(x_raw, model.distribution)

    x_dist, _, _ = model(x_in)
    rows = [x_in, image_means(model, x_dist.probs), x_dist.sample().float() / (1 if model.distribution == "bernoulli" else 255)]
    names = ["input", "reconstruction (mean)", "reconstruction (sample)"]

    fig, axes = plt.subplots(3, n, figsize=(n * 0.9, 3.2))
    for r, (row, name) in enumerate(zip(rows, names)):
        for c in range(n):
            axes[r, c].imshow(row[c].squeeze().cpu(), cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
        axes[r, 0].set_title(name, fontsize=8, loc="left")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


@torch.no_grad()
def plot_samples(model, title, save_path, n=32):
    model.eval()
    device = next(model.parameters()).device
    z = torch.randn(n, model.latent_dim, device=device)
    probs = model.decoder(z)
    means = image_means(model, probs)
    samples = model._make_distribution(probs).sample().float()
    if model.distribution == "categorical":
        samples = samples / 255.0

    fig, axes = plt.subplots(4, n // 2, figsize=(n // 2 * 0.9, 4))
    for i in range(n // 2):
        for r, imgs in enumerate([means[: n // 2], samples[: n // 2], means[n // 2 :], samples[n // 2 :]]):
            axes[r, i].imshow(imgs[i].squeeze().cpu(), cmap="gray", vmin=0, vmax=1)
            axes[r, i].axis("off")
    fig.suptitle(title + "\n(rows 1 and 3: decoder means, rows 2 and 4: sampled pixels)", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def run_q7(distribution="bernoulli", epochs=30, latent_dim=20, hidden_dim=256, batch_size=128, lr=1e-3):
    torch.manual_seed(0)
    print(f"=== Q7: {distribution} VAE (latent_dim={latent_dim}, hidden_dim={hidden_dim}, "
          f"batch_size={batch_size}, lr={lr:.0e}, epochs={epochs}) ===")
    train_set, val_set = load_mnist()
    model = VAE(latent_dim=latent_dim, hidden_dim=hidden_dim, distribution=distribution)
    train_losses, val_losses = train_vae(model, train_set, val_set, epochs=epochs, batch_size=batch_size, lr=lr)

    name = f"Q7 {distribution.capitalize()} VAE"
    plot_losses(train_losses, val_losses, name, f"figures/q7_{distribution}_loss.png")
    plot_reconstructions(model, val_set, f"{name}: validation reconstructions", f"figures/q7_{distribution}_reconstructions.png")
    plot_samples(model, f"{name}: samples", f"figures/q7_{distribution}_samples.png")
    return model


if __name__ == "__main__":
    run_q7("bernoulli", epochs=30)
    run_q7("categorical", epochs=10)
