# Model artifacts

Large model files and experiment checkpoints are excluded from Git.

Expected inference layout:

```text
models/
├── finetuned_esm2_ia3_150M/
│   ├── adapter_config.json
│   └── adapter_model.safetensors
├── net_best_aimp_model_ia3.pth
└── stable_ia3_model.pth
```

The ESM-2 base model defaults to
`facebook/esm2_t30_150M_UR50D` and can be downloaded automatically by
Transformers. For offline inference, set `ESM_BASE_MODEL` to a local directory.

The remaining paths can be changed through the variables documented in
`.env.example`.

The checkpoints are not included because the local experiment directory
contains more than 3 GB of base-model weights, optimizer states and intermediate
checkpoints. Publish final weights separately through a versioned model registry
or a GitHub Release after confirming the dataset and checkpoint distribution
rights.
