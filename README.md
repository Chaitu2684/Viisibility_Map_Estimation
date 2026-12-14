# Visibility Map Estimation (Deep Learning)

A deep learning project for visibility map estimation using a U-Net architecture trained with L1 loss on the TID2013 image dataset.

## Project Structure

```text
├── SRC/                  # Model, training, and evaluation source code
├── checkpoints/          # Training logs (history.csv) and epoch visualizations (.png)
│   ├── overfit/          # Overfit sanity-check logs and plots
│   └── unet_l1/          # U-Net L1 training logs
├── DATA/                 # Local dataset directory (excluded from Git)
├── .gitignore            # Excludes .venv/, DATA/, __pycache__/, and *.pt weights
└── README.md
