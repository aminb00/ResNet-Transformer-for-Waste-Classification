## ResNet-Transformer for Waste Classification

Deep Learning Assignment 2 (UniBG): 9-class waste classifier (Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash, Vegetation) that combines a pre-trained ResNet-18 backbone with a Transformer encoder to capture global relationships between image patches.

![Dataset samples](figures/labels.png)

### Repo contents
- `Assignment2.ipynb`: main notebook for training, hyperparameter tuning, and uploading the model to Hugging Face.
- `Evaluation_assignment2.ipynb`: notebook to download the checkpoint from Hugging Face and evaluate on a test set.
- `DLassignment2_AminBorqal.pdf`: short report with objectives and architectural description.
- `figures/`: dataset sample, architecture diagram, and learning-curve plots.

### Requirements
- Python 3.10+; GPU (CUDA) recommended.
- Packages: `torch`, `torchvision`, `numpy`, `matplotlib`, `huggingface_hub`, `nbformat`, `pypdf` (only if you want to read the PDF via script).
- Quick install:
  ```
  pip install torch torchvision numpy matplotlib huggingface_hub nbformat pypdf
  ```

### Data
- Expected training layout: `train/<class>/*.jpg`. The notebook performs an 80/20 train/val split with `torch.utils.data.random_split`.
- For testing, `Evaluation_assignment2.ipynb` expects `test/<class>/*.jpg` (you can point it to your validation set for local checks).
- Classes: Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash, Vegetation.

### Model architecture
- Backbone: pre-trained ResNet-18 with the last two layers removed; optionally unfreeze `layer4` for fine-tuning.
- Projection: linear layer mapping 512-dim features to `embed_dim`.
- Transformer encoder: CLS token, positional embedding, `num_layers` encoder layers with multi-head self-attention (`num_heads`).
- Head: LayerNorm + Linear on the CLS token for 9 classes.

![Architecture](figures/architecture.png)

### Training setup
- Split: 80/20 train/validation for every configuration.
- Optimizer/Loss: Adam (lr=1e-4), CrossEntropyLoss.
- Early stopping: patience = 5 epochs; up to 50 epochs.
- Augmentations (Config 4): RandomCrop, RandomHorizontalFlip, ColorJitter.
- Hardware (runs in report): MacBook Air M3 (CPU) 16 GB RAM.
- Checkpoint: best model saved as `resnet_transformerConfig4.pth` and uploaded to Hugging Face (`aminb00/assignment2`, public).

### Hyperparameter tuning results

| Config | EMBED_DIM | HEADS | LAYERS | Extras                     | Best Val Acc (%) |
|--------|-----------|-------|--------|----------------------------|------------------|
| 1      | 256       | 8     | 2      | —                          | 78.05            |
| 2      | 128       | 4     | 3      | —                          | 77.14            |
| 3      | 512       | 8     | 4      | —                          | 79.10            |
| **4**  | **256**   | **8** | **2**  | **Aug + unfreeze layer4**  | **80.15**        |

Config 4 (augmentation + partial backbone fine-tuning) is the selected model for upload.

### Learning curves
- Config 1: ![Config 1](figures/config1.png)
- Config 2: ![Config 2](figures/config2.png)
- Config 3: ![Config 3](figures/config3.png)
- Config 4: ![Config 4](figures/config4.png)

### Training and tuning workflow (in `Assignment2.ipynb`)
1) Set dataset paths (`train_path = "train"`), optional `SUBSET_SIZE` for debug, and `BATCH_SIZE` (16 by default).
2) Run the train/val split cell (80/20) and model definition.
3) Train with the chosen config; `train_model` logs loss/accuracy and keeps the best weights in RAM (early stopping).
4) Visualize curves with `plot_history` and choose the best configuration.
5) Save weights (e.g., `resnet_transformerConfig4.pth`) for upload.

### Upload to Hugging Face
- Before running upload cells, export your personal token:
  ```
  export HF_TOKEN=hf_...your_token...
  ```
- Choose `repo_id` as `username/model`. The code uses `HfApi.create_repo` with `exist_ok=True` and a public repo (required for evaluation).
- `api.upload_file` pushes the checkpoint to the HF repo; verify on huggingface.co that the file is present.
- Security note: the notebook reads the token from the environment to avoid committing secrets.

### Evaluation (in `Evaluation_assignment2.ipynb`)
1) Use the same training config (embed/head/layer = Config 4) and the same normalizations.
2) Download the checkpoint from HF with `hf_hub_download` by specifying `repo_id` and the uploaded filename.
3) Load weights with `model.load_state_dict(...)`.
4) Run the test loop to compute accuracy on `testloader`. For local checks, point `test_path` to a validation set.

### Publish on GitHub
1) Create the repository on GitHub (UI) and copy the SSH/HTTPS URL.
2) Locally:
   ```
   cd /Users/aminborqal/Desktop/Assignment2_Borqal
   git init
   git add README.md Assignment2.ipynb Evaluation_assignment2.ipynb DLassignment2_AminBorqal.pdf
   git commit -m "Add ResNet-Transformer assignment"
   git remote add origin <GITHUB_REPO_URL>
   git push -u origin main
   ```
3) Before pushing, add `.gitignore` entries for weights (`*.pth`) and temp files to keep the repo light.
4) Optionally add a GitHub Actions workflow for lint/tests.

### Notes
- Run notebooks on GPU (Colab or local CUDA) for reasonable training times.
- Update the README with your best validation/test metrics once you have them.
- If you change hyperparameters or the HF filename, keep the Evaluation notebook in sync.

