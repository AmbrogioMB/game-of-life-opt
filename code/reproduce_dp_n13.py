"""Reproduce the single DP pass certifying the one-step optimum on the 13 x 13 square."""
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np

from gol import dp, simulate


def check_embedding(n, seed, expected):
    """Embed a seed of side n-1 and test its attained ratio in one DP pass."""
    embedded = simulate.from_cells(n, simulate.to_cells(n - 1, seed))
    image = simulate.step(embedded, simulate.neighbour_lists(n, 's'), n)
    rate = Fraction(image.bit_count(), embedded.bit_count())
    if rate != expected:
        raise ValueError(f'The embedded seed attains {rate}, expected {expected}.')
    p, q = rate.numerator, rate.denominator
    print(f'{n} x {n} square: {embedded.bit_count()} seed cells produce '
          f'{image.bit_count()} live cells (ratio {rate}).', flush=True)

    bits, cnt3, cnt2 = dp._tables(n, wrap=False)
    populations = bits.sum(axis=1, dtype=np.int64)
    value, _, _, _ = dp._maximise_surrogate(n, p, q, bits, cnt3, cnt2, populations)
    print(f'F({p}, {q}) = {value}', flush=True)
    if value != 0:
        raise ValueError(f'The embedded seed is suboptimal on the {n} x {n} square.')
    return rate


if __name__ == '__main__':
    source = Path(__file__).resolve().parents[1] / 'data' / 'eos_dp_n12.csv'
    with source.open(newline='', encoding='utf-8') as fh:
        row, = (r for r in csv.DictReader(fh)
                if (r['method'], r['n'], r['T'], r['topology'], r['status'])
                == ('dp', '12', '1', 's', 'OPTIMAL'))
    rate = check_embedding(13, simulate.decode(12, row['board']), Fraction(34, 13))
    print(f'Certified one-step optimum: {rate}.')
