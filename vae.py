import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.distributions import Bernoulli, Categorical

from helpers_4a import log_bernoulli, log_categorical


class Decoder(nn.Module):
    def __init__(
        self,
        latent_dim: int = 20,
        hidden_dim: int = 256,
        distribution: str = "bernoulli",
    ):
        super().__init__()
        if distribution not in ("bernoulli", "categorical"):
            raise ValueError("distribution must be 'bernoulli' or 'categorical'")

        self.latent_dim = latent_dim
        self.distribution = distribution
        self.image_shape = (1, 28, 28)

        out_features = 28 * 28 if distribution == "bernoulli" else 28 * 28 * 256

        # Two linear layers with a ReLU activation
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Deterministically maps z of shape (batch_size, latent_dim) to
        distribution probabilities:
          - bernoulli:   (batch_size, 1, 28, 28), values in (0, 1)
          - categorical: (batch_size, 1, 28, 28, 256), sums to 1 over dim=-1
        """
        batch_size = z.size(0)
        h = self.net(z)

        if self.distribution == "bernoulli":
            h = h.view(batch_size, *self.image_shape)
            return torch.sigmoid(h)

        h = h.view(batch_size, *self.image_shape, 256)
        return torch.softmax(h, dim=-1)


def plot_samples(samples: torch.Tensor, title: str, vmax: int, save_path: str | None = None):
    samples = samples.detach().cpu()
    fig, axes = plt.subplots(4, 4, figsize=(5, 5))
    for ax, img in zip(axes.flat, samples):
        ax.imshow(img.squeeze(0), cmap="gray", vmin=0, vmax=vmax)
        ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def test_q1():
    torch.manual_seed(0)
    latent_dim = 20
    z = torch.randn(16, latent_dim)

    # Bernoulli decoder (uninitialized)
    dec_bern = Decoder(latent_dim=latent_dim, hidden_dim=256, distribution="bernoulli")
    with torch.no_grad():
        bern_probs = dec_bern(z)
        bern_samples = Bernoulli(probs=bern_probs).sample()

    print("Bernoulli probs:", bern_probs.shape, "| samples:", bern_samples.shape)
    print(
        "helpers_4a.log_bernoulli test shape:",
        log_bernoulli(bern_samples, bern_probs, reduction="sum", dim=(1, 2, 3)).shape,
    )
    plot_samples(bern_samples, "Q1: Uninitialized Bernoulli Decoder", vmax=1)


    # Categorical decoder (uninitialized; smaller hidden_dim keeps it fast & light in RAM)
    dec_cat = Decoder(latent_dim=latent_dim, hidden_dim=128, distribution="categorical")
    with torch.no_grad():
        cat_probs = dec_cat(z)
        cat_samples = Categorical(probs=cat_probs).sample()

    print("Categorical probs:", cat_probs.shape, "| samples:", cat_samples.shape)
    print(
        "helpers_4a.log_categorical test shape:",
        log_categorical(cat_samples, cat_probs, num_classes=256, reduction="sum", dim=(1, 2, 3, 4)).shape,
    )
    plot_samples(cat_samples, "Q1: Uninitialized Categorical Decoder", vmax=255)

class Encoder(nn.Module):
    def __init__(self, latent_dim: int = 20, hidden_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim

        # Shared hidden layer mirroring the Decoder architecture
        self.net = nn.Sequential(
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(),
        )
        # Separate linear heads for mean and log-variance (deterministic mapping)
        self.fc_mean = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Deterministically maps images x of shape (batch_size, 1, 28, 28)
        or (batch_size, 28, 28) to (mean, log_var) of a diagonal Gaussian,
        each with shape (batch_size, latent_dim).
        """
        x_flat = x.reshape(x.size(0), -1)
        h = self.net(x_flat)
        mean = self.fc_mean(h)
        log_var = self.fc_log_var(h)
        return mean, log_var

def test_q2():
    torch.manual_seed(0)
    latent_dim = 20
    dummy_x = torch.rand(16, 1, 28, 28)

    enc = Encoder(latent_dim=latent_dim, hidden_dim=256)
    with torch.no_grad():
        mean, log_var = enc(dummy_x)

    print("Encoder mean:", mean.shape, "| log_var:", log_var.shape)
    print(
        "Finite values:",
        torch.isfinite(mean).all().item() and torch.isfinite(log_var).all().item(),
    )


if __name__ == "__main__":
    # test_q1()
    test_q2()

