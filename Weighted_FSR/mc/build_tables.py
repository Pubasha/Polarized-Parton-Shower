"""Reproduce the deterministic inverse-CDF tables used by this shower."""
from pathlib import Path
import argparse
import numpy as np
from params import CF, Zmin


def quark_integral(z):
    return 0.5 * CF * (
        -(z - Zmin) * (2.0 + z + Zmin)
        - 4.0 * np.log((1.0 - z) / (1.0 - Zmin))
    )


def build(entries):
    # These are evenly spaced cumulative probabilities, not random samples.
    u = (np.arange(entries) + 0.5) / entries
    logit_min = np.log(Zmin / (1.0 - Zmin))
    sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))
    gg = sigmoid(logit_min + u * (-logit_min - logit_min))

    extent = 0.5 - Zmin
    pair = np.empty_like(u)
    left = u <= 0.5
    pair[left] = 0.5 - extent * np.sqrt(1.0 - 2.0 * u[left])
    pair[~left] = 0.5 + extent * np.sqrt(2.0 * u[~left] - 1.0)

    # Invert the quark CDF using the original grid and three Newton updates.
    normalization = quark_integral(1.0 - Zmin)
    grid = sigmoid(np.linspace(logit_min, -logit_min, 100_001))
    quark = np.interp(u, quark_integral(grid) / normalization, grid)
    targets = u * normalization
    for _ in range(3):
        quark -= (quark_integral(quark) - targets) / (CF * (1.0 + quark**2) / (1.0 - quark))
        quark = np.clip(quark, Zmin, 1.0 - Zmin)
    return {'InvertPq': quark, 'InvertPg_gg': gg, 'InvertPg_qqbar': pair}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entries', type=int, default=1_000_000)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'tables')
    args = parser.parse_args()
    if args.entries < 1 or not 0 < Zmin < 0.5:
        parser.error('Require positive entries and 0 < Zmin < 0.5')
    args.output.mkdir(parents=True, exist_ok=True)
    for name, values in build(args.entries).items():
        path = args.output/f'polarized_split:{name}.npy'
        if path.exists():
            if not np.array_equal(np.load(path, allow_pickle=False), values):
                raise ValueError(f'{path} differs; use a new --output directory')
            print(f'Verified {path.name}')
        else:
            np.save(path, values)
            print(f'Built {path.name}')


if __name__ == '__main__':
    main()
