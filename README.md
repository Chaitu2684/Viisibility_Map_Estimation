Visibility Map Estimation (Deep Learning)

About This Project:
Visibility map estimation predicts where and how strongly image distortions (such as noise, blur, or compression artifacts) are perceptible to the human eye. Given a reference image and its distorted counterpart, the model generates a pixel-wise visibility map highlighting the exact regions where quality degradation is noticeable.

This project uses a U-Net deep learning architecture trained with L1 loss on the TID2013 image quality assessment dataset. It includes an overfit sanity-check pipeline to verify model convergence and a full U-Net L1 training workflow with logged metrics and epoch-by-epoch visual outputs.

Project Structure:
- SRC/                  : Model architecture, training, and evaluation source code
- checkpoints/          : Training logs (history.csv) and epoch visualizations (.png)
  - overfit/            : Overfit sanity-check logs and plots
  - unet_l1/            : U-Net L1 training logs
- DATA/                 : Local dataset directory (excluded from Git)
- .gitignore            : Excludes .venv/, DATA/, __pycache__/, and *.pt weights
- requirements.txt      : Python dependencies
- README.md             : Project documentation

Setup:
1. Clone the repository:
   git clone https://github.com/Chaitu2684/Viisibility_Map_Estimation.git
   cd Viisibility_Map_Estimation

2. Create and activate a virtual environment:
   python -m venv .venv
   Windows: .venv\Scripts\activate
   macOS/Linux: source .venv/bin/activate

3. Install dependencies:
   pip install -r requirements.txt

Dataset (TID2013):
The raw dataset is excluded from this repository due to GitHub's file size limits.
1. Download the TID2013 dataset from https://www.ponomarenko.info/tid2013.htm (or via Kaggle).
2. Extract it into the DATA/ directory so the path matches:
   DATA/tid2013/
   - distorted_images/
   - reference_images/
   - metrics_values/
   - mos.txt

Checkpoints & Results:
- Model weight files (*.pt) are excluded from version control.
- Training loss histories (history.csv) and visual progress snapshots (viz_epoch*.png) are tracked under checkpoints/.
