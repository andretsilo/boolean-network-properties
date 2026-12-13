# 08 - Gene-weighted readout for the Boolean-logic GNN

## Why

`notebooks/05_what_switches_psi.ipynb`: in pairs of train networks from the same family that
differ by 1-3 edges, edits of edges *into* gene 13 flip psi 73% of the time (next gene, 23: 30%);
edits of edges out of 13 flip it 0.5%. The most decisive edges all point into 13 (37->13 99%,
4->13 98%, 18->13 80%). Adding or removing an edge almost never flips psi (0.3-0.4%); changing its
necessary / sufficient flag does (7.9%). Psi is read off the logic rule of gene 13, yet the
Boolean-logic GNN (Kaggle 0.895) averages all 53 gene states before deciding.

## Hypothesis

A learned weight per gene in the readout (weighted sum of final gene states added to mean and sum)
lets the classifier read gene 13 directly: Kaggle above 0.895, and the learned weights peak at
gene 13. Gene 13 keeps its role in the unfamiliar test half (unlike inputs and outputs), so this
should transfer. Only the readout changes.

## Setup

- Kaggle: `boolean_gnn_gene_readout_full`, compared with `boolean_gnn_full` (0.895).
- Learned gene weights: `BooleanGNN.gene_importance()`.

## Outcome

See `OUTCOME.md` (written after the run).
