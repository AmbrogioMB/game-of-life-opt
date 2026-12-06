"""Rows of zero loss in optimal seeds on the flat square (T = 1).

    python lossless_rows.py                       # n = 3..9, writes ../data/lossless_rows.csv
    python lossless_rows.py --n 5 6 --out rows.csv

In the proof of thm:square-upper the loss of a cell c of Z^2 is w(c) - 3 if c is alive after one
step and w(c) otherwise, where w(c) is the number of live cells of the seed (extended by zero) in
the 3 x 3 window centred at c.  The loss of a row is the sum over all its cells, including the two
just outside the board; it is a multiple of 3.

For each n this program decides whether some optimal seed has a board row of zero loss.  With the
optimum G = P/Q read from the dynamic-program results, a seed X with image Y is optimal if and only
if Q|Y| - P|X| = 0, and no nonempty seed has a positive value.  A transfer matrix over rows (state:
two consecutive rows and whether a live cell has occurred yet), run forwards and backwards, gives
for every board row i the largest value of Q|Y| - P|X| over nonempty seeds whose row i has zero
loss.  If it is negative, no optimal seed has row i lossless; by the transpose symmetry of the
square the same then holds for column i.

Result for n = 3..9 (data/lossless_rows.csv): negative for every row, so every optimal seed has
positive loss in every row and every column of the board.

Cost: tables of 2^(3n) entries; n = 9 needs about 1 GB of memory and a few minutes, n = 10 about
eight times as much.  The exhaustive cross-check for n = 3, 4 is in tests/test_gol.py.
"""
import argparse
import csv
import sys
import time
from fractions import Fraction

import numpy as np

NEG = -(10 ** 9)


def transition_tables(n, P, Q):
    """val[a, b, c] = Q * (live cells of row b after one step) - P * (live cells of row b),
    lossless[a, b, c] = (row b has zero loss), for rows a, b, c (bitmasks, bit j = column j)
    stacked from top to bottom."""
    S = 1 << n
    v = np.arange(S)
    bits = (v[:, None] >> np.arange(n)[None, :]) & 1
    pad = np.zeros((S, n + 4), dtype=np.int64)
    pad[:, 2:n + 2] = bits                          # columns -2 .. n+1
    h = pad[:, :-2] + pad[:, 1:-1] + pad[:, 2:]     # horizontal triple sums, columns -1 .. n
    alive = pad[:, 1:-1]                            # columns -1 .. n
    pop = bits.sum(axis=1)
    val = np.empty((S, S, S), dtype=np.int32)
    lossless = np.empty((S, S, S), dtype=bool)
    for b in range(S):
        w = h[:, None, :] + h[b][None, None, :] + h[None, :, :]   # window sums, (a, c, column)
        born = (w == 3) | ((w == 4) & (alive[b][None, None, :] == 1))
        born[:, :, 0] = False                       # columns -1 and n lie outside the board
        born[:, :, -1] = False
        loss = np.where(born, w - 3, w).sum(axis=2)
        val[:, b, :] = Q * born.sum(axis=2) - P * pop[b]
        lossless[:, b, :] = loss == 0
    return val, lossless


def best_with_lossless_row(n, P, Q):
    """(best value over nonempty seeds, [best value over nonempty seeds with row i lossless])."""
    val, lossless = transition_tables(n, P, Q)
    S = 1 << n
    nz = np.arange(S) != 0
    # F[k][a, b, f]: rows k-1 = a, k = b; best value of rows 0..k-1; f = a live cell in rows 0..k.
    F = [None] * (n + 1)
    F[0] = np.full((S, S, 2), NEG, dtype=np.int64)
    F[0][0, ~nz, 0] = 0                             # row -1 is empty
    F[0][0, nz, 1] = 0
    for k in range(n):
        new = np.full((S, S, 2), NEG, dtype=np.int64)
        for b in range(S):
            for f in (0, 1):
                best = (F[k][:, b, f][:, None] + val[:, b, :]).max(axis=0)   # over a, per c
                if k == n - 1:
                    best[1:] = NEG                  # row n lies outside the board
                for g in (0, 1):
                    mask = (nz | bool(f)) if g else (~nz & (not f))
                    new[b, :, g] = np.where(mask, np.maximum(new[b, :, g], best), new[b, :, g])
        F[k + 1] = new
    overall = int(F[n][:, 0, 1].max())
    # B[k][a, b, g]: rows k-1 = a, k = b; best value of rows k..n-1; g = a live cell in rows k..n-1.
    B = [None] * (n + 1)
    B[n] = np.full((S, S, 2), NEG, dtype=np.int64)
    B[n][:, 0, 0] = 0
    for k in range(n - 1, -1, -1):
        new = np.full((S, S, 2), NEG, dtype=np.int64)
        for b in range(S):
            for g in (0, 1):
                best = (val[:, b, :] + B[k + 1][b, :, g][None, :]).max(axis=1)   # over c, per a
                gg = 1 if (b != 0 or g) else 0
                new[:, b, gg] = np.maximum(new[:, b, gg], best)
        B[k] = new
    rows = []
    for i in range(n):
        top = NEG
        for b in range(S):
            f1, f0 = F[i][:, b, 1], F[i][:, b, 0]
            g_any = np.maximum(B[i + 1][b, :, 0], B[i + 1][b, :, 1])
            g1 = B[i + 1][b, :, 1]
            tot = np.maximum(f1[:, None] + g_any[None, :], f0[:, None] + g1[None, :])
            tot = np.where(lossless[:, b, :], tot + val[:, b, :], NEG)
            top = max(top, int(tot.max()))
        rows.append(top)
    return overall, rows


def known_optima(path):
    """{n: Fraction} for the square at T = 1 from a dynamic-program results file."""
    out = {}
    with open(path, encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            if r['topology'] == 's' and r['T'] == '1' and r['status'] == 'OPTIMAL':
                out[int(r['n'])] = Fraction(int(r['numerator']), int(r['denominator']))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--n', type=int, nargs='+', default=list(range(3, 10)))
    ap.add_argument('--dp', default='../data/dp_small.csv',
                    help='dynamic-program results with the optima')
    ap.add_argument('--out', default='../data/lossless_rows.csv')
    args = ap.parse_args()
    optima = known_optima(args.dp)
    fields = ['n', 'numerator', 'denominator', 'row', 'best_value_row_lossless',
              'best_value_nonempty', 'lossless_in_some_optimum', 'seconds']
    with open(args.out, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, lineterminator='\n')
        wr.writeheader()
        for n in args.n:
            G = optima[n]
            t0 = time.time()
            overall, rows = best_with_lossless_row(n, G.numerator, G.denominator)
            secs = round(time.time() - t0, 3)
            if overall != 0:
                sys.exit(f'n={n}: best value {overall}, so {G} is not the optimum')
            for i, v in enumerate(rows):
                wr.writerow({'n': n, 'numerator': G.numerator, 'denominator': G.denominator,
                             'row': i, 'best_value_row_lossless': v, 'best_value_nonempty': overall,
                             'lossless_in_some_optimum': int(v == 0), 'seconds': secs})
            fh.flush()
            verdict = 'some optimal seed has one' if max(rows) == 0 else 'none in any optimal seed'
            print(f'n={n}  G={G}  best value with a lossless row: {max(rows)}  ({verdict})'
                  f'  {secs:.1f} s', flush=True)


if __name__ == '__main__':
    main()
