# Deep Learning, Assignment 4A: Variational Auto-Encoders

VAEs in PyTorch, trained on MNIST.

| File | Content |
|---|---|
| `helpers_4a.py` | Helper functions provided with the assignment |
| `vae.py` | Questions 1, 2, 4 and 5: `Decoder`, `Encoder`, `sample`, `kl` and `VAE`, with tests |
| `train.py` | Questions 6 and 7: ELBO loss, training loop and the plots of the trained models |
| `latent.py` | Questions 8 and 9: 2D latent space, Gaussian prior with full covariance, tests and plots |
| `results_q7.txt`, `results_q8.txt`, `results_q9.txt` | Training logs with the numbers used in the report |
| `figures/` | Figures used in the report |

## How to run

Requires Python 3.9 or newer.

```
pip install torch torchvision numpy matplotlib
python vae.py      # tests for question 5
python train.py    # question 7 (about 1 hour on CPU, mostly the categorical model)
python latent.py   # questions 8 and 9 (about 15 minutes on CPU)
```

MNIST is downloaded to `data/` the first time. The numbers in the report come from CPU runs; a GPU gives slightly different numbers.
