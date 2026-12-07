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
- MongoDB-backed single-account sign-in with sessions that survive page reloads.
- Per-account history of uploaded images and generated makeovers.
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
- A MongoDB Atlas connection string (see [Database setup](#database-setup))

## Installation

From PowerShell:

```powershell
git clone https://github.com/annu0088/Image_Makeover.git
cd Image_Makeover
git submodule update --init --recursive

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, use the environment's Python
directly with `.venv\Scripts\python.exe`.

## Model checkpoints

The model weights are kept in a separate private GitHub repository and checked
out under `private_models/`; they are not published in this public repository.
The Render GitHub App must have access to both this repository and the private
checkpoint repository for Render to fetch the submodule. Local clones need
access to the private repository and must initialize submodules as shown above.
If you store the files elsewhere, set `VGG_CHECKPOINT` and `DECODER_CHECKPOINT`
to their deployed paths.

The expected filenames are:

```text
private_models/
├── vgg_normalised.pth
└── decoder.pth
```

The app also checks the project root and `models/` for local copies. Override
the default paths with environment variables:

```powershell
$env:VGG_CHECKPOINT = "C:\path\to\vgg_normalised.pth"
$env:DECODER_CHECKPOINT = "C:\path\to\decoder.pth"
```

The checkpoint files are gitignored, so a Git-based Render deploy will not
include your local copies. Provide both files to the deployment using mounted
storage or another private distribution method, then set `VGG_CHECKPOINT` and
`DECODER_CHECKPOINT` to their paths. Only add the weights to Git if you have
permission to redistribute them and the repository can accommodate their size.
Do not deploy until both files are available to the service.

## Database setup

Create a MongoDB Atlas cluster and database user. Copy `.env.example` to `.env`
and set your connection string there:

```text
MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>/<database>
MONGODB_DATABASE=image_makeover
```

Replace the example URI with your real Atlas connection string; URL-encode any
special characters in the password. The app loads `.env` locally. The app
connects directly to Atlas from the server with PyMongo; a browser-side API key
is not used. In Render, add `MONGODB_URI` and (optionally)
`MONGODB_DATABASE` under the service's **Environment** settings instead of
uploading `.env`. Keep the connection string private; `.env` is gitignored.
After changing environment variables, redeploy the Render service. Allow the
Render service's outbound IP addresses to connect to the Atlas cluster in Atlas
Network Access. The database connection is made by Render, not by each
visitor's device, so one working server-side configuration serves all devices.

If Render reports a DNS resolution timeout for a `mongodb+srv://` URI, verify
that the URI in Render matches the current Atlas connection string and that the
cluster is running. If the timeout persists, copy the **Standard Connection
String** (`mongodb://...`) from Atlas's **Connect → Drivers** dialog and set
that complete string as `MONGODB_URI` in Render; do not construct or simplify
the host list yourself. Save the setting and redeploy. Atlas Network Access
must still allow the Render service's outbound IP addresses. A DNS timeout
occurs before Atlas checks that network-access rule, so changing the rule alone
will not fix DNS resolution.

The app creates these collections and indexes automatically:

- `users`: the single account, with a salted password hash (never the password).
- `sessions`: opaque sign-in sessions; logging out revokes the active session.
- `image_history`: resized uploaded photos and generated results stored as JPEG
  binary data, associated with the account.

The sign-in cookie survives page reloads and remains valid until logout (or
until the browser's ten-year cookie limit). Existing local credentials in
`.streamlit/auth.db` are migrated to MongoDB on first connection if present.
Uploaded photos are reduced to at most 1024 pixels on the longest side before
being stored. The app displays the most recent 20 history items.

## Start the app

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

### First sign-in

On the first launch, create a username and a password of at least 12 characters.
The account and password hash are stored in MongoDB. This app currently supports
one account; use **Sign out** to revoke the active browser session.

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
|-- database.py            # MongoDB account, session, and image-history storage
|-- content_data/          # Example content photos
|-- style_data/            # Example style artworks
|-- models/                # Local model checkpoints (not tracked by Git)
|-- utils/
|   |-- models.py          # VGG encoder and image decoder
|   |-- utils.py           # AdaIN and image utilities
|-- requirements.txt
|-- tests/
|   |-- test_database.py
|-- README.md
```

## Troubleshooting

- **Checkpoint not found:** Confirm both model files are present under `models/`
  in the deployed service or set `VGG_CHECKPOINT` and `DECODER_CHECKPOINT`.
- **MongoDB connection failed:** Set `MONGODB_URI` in the local environment or
  Render service settings, confirm the Atlas cluster is running, and allow the
  Render service's outbound IP addresses in Atlas Network Access. For a
  persistent `mongodb+srv://` DNS resolution timeout on Render, use the
  Standard Connection String from Atlas as described above, then redeploy.
- **Slow processing:** CPU inference is supported but can be slower; install a
  compatible CUDA-enabled PyTorch build to use an NVIDIA GPU. Inference is
  capped at 256 pixels on the longest side to reduce memory use on Render's
  free instance, so generated results have lower resolution. CPU inference uses
  one PyTorch thread to avoid oversubscribing the small free instance.
- **Forgot the local password:** Stop Streamlit, remove `.streamlit/auth.db`,
  restart the app, and create the account again.

## GitHub

[View the Image Makeover project on GitHub](https://github.com/annu0088/Image_Makeover).
