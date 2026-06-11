# Data

The original AMP/AVP research datasets are not redistributed in this
repository because their source licenses and redistribution terms must be
checked separately.

The Streamlit interface expects the following optional files:

```text
data/
├── training_data.csv
├── val_data.csv
└── independent_test.csv
```

Each CSV uses this schema:

```csv
Seq,Label
SVLGKSVAKHLPHVVPVIAEKTG,1
MVSKGEELFTGVVPILVELDGDVNGQK,0
```

`Label=1` denotes a positive peptide sample and `Label=0` denotes a negative
sample. The public `sample_sequences.csv` file is only an input-format example,
not a training or evaluation dataset.
