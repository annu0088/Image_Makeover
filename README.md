# Image Makeover

<p align="center">
  <a href="https://github.com/annu0088/Image_Makeover">
    <img src="https://img.shields.io/badge/GitHub-View%20project-181717?style=for-the-badge&logo=github&logoColor=white" alt="View Image Makeover on GitHub">
  </a>
  <img src="https://img.shields.io/badge/Streamlit-app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Built with Streamlit">
  <img src="https://img.shields.io/github/stars/annu0088/Image_Makeover?style=social" alt="GitHub stars">
</p>

Turn a photo into a work of art with neural style transfer. Upload a **content
photo** and a **style artwork**, adjust the style strength, and download the
result as a PNG.

## Features

- Neural style transfer using VGG features and Adaptive Instance Normalization
  (AdaIN).
- Upload JPG, JPEG, or PNG content and style images.
- Adjust the strength of the applied style.
- Preview both inputs and download the finished PNG.
- Responsive Streamlit interface with animated rainbow accents.
- First-run account setup and sign-in.
- Automatically uses CUDA when available; otherwise runs on CPU.

## How it works

```text
Content photo --+
                +--> VGG features --> AdaIN --> Decoder --> PNG result
Style artwork --+
```

The content image provides the structure. The style image provides feature
statistics that AdaIN applies to the content before the decoder creates the
output image.

## Requirements

- Python
- The packages listed in [`requirements.txt`](requirements.txt)
- VGG and decoder model checkpoints (see [Model checkpoints](#model-checkpoints))

## Installation

From PowerShell:

```powershell
git clone https://github.com/annu0088/Image_Makeover.git
cd Image_Makeover

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, use the environment's Python
directly with `.venv\Scripts\python.exe`.

## Model checkpoints

The model weights are not included in Git. Place the trained checkpoints at:

```text
models/
├── vgg_normalised.pth
└── decoder.pth
```

The app also checks the project root and the configured experiment paths for
alternative checkpoint filenames. You can override the paths with environment
variables:

```powershell
$env:VGG_CHECKPOINT = "C:\path\to\vgg_normalised.pth"
$env:DECODER_CHECKPOINT = "C:\path\to\decoder.pth"
```

## Start the app

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

### First sign-in

On the first launch, create a username and a password of at least 12 characters.
The app stores a salted password hash in `.streamlit/auth.db`; it does not store
the password as plain text. This local database is gitignored.

To reset the local account, stop the app, remove `.streamlit/auth.db`, and start
the app again. The account is local to this app installation; use persistent
storage if deploying somewhere that does not retain local files.

## Use

1. Sign in.
2. Upload a content photo and a style artwork.
3. Set the **Style strength** slider.
4. Select **Create my makeover**.
5. Preview and download the PNG result.

## Project layout

```text
Image_Makeover/
|-- app.py                 # Streamlit UI, login, and image-transfer flow
|-- content_data/          # Example content photos
|-- style_data/            # Example style artworks
|-- models/                # Local model checkpoints (not tracked by Git)
|-- utils/
|   |-- models.py          # VGG encoder and image decoder
|   |-- utils.py           # AdaIN and image utilities
|-- requirements.txt
|-- README.md
```

## Troubleshooting

- **Checkpoint not found:** Confirm both model files are present under `models/`
  or set `VGG_CHECKPOINT` and `DECODER_CHECKPOINT`.
- **Slow processing:** CPU inference is supported but can be slower; install a
  compatible CUDA-enabled PyTorch build to use an NVIDIA GPU.
- **Forgot the local password:** Stop Streamlit, remove `.streamlit/auth.db`,
  restart the app, and create the account again.

## GitHub

[View the Image Makeover project on GitHub](https://github.com/annu0088/Image_Makeover).
