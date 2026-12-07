import base64
from io import BytesIO
import os
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization


BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_checkpoint(explicit_path, candidates):
    if explicit_path:
        return Path(explicit_path).expanduser()

    for candidate in candidates:
        path = BASE_DIR / candidate
        if path.is_file():
            return path
    return None


@st.cache_resource
def load_models(vgg_path, decoder_path):
    encoder = VGGEncoder(str(vgg_path)).to(DEVICE)
    decoder = Decoder().to(DEVICE)
    decoder_state = torch.load(str(decoder_path), map_location=DEVICE)
    if not isinstance(decoder_state, dict):
        raise TypeError("The decoder checkpoint must contain a state dictionary")
    if "state_dict" in decoder_state:
        decoder_state = decoder_state["state_dict"]

    if any(key.startswith("net.") for key in decoder_state):
        decoder.load_state_dict(decoder_state)
    else:
        decoder.net.load_state_dict(decoder_state)

    encoder.eval()
    decoder.eval()
    return encoder, decoder


def style_transfer(content_image, style_image, encoder, decoder, alpha, device):
    content_transform = transforms.Compose([
        transforms.Resize(512),
        transforms.ToTensor()
    ])

    style_transform = transforms.Compose([
        transforms.Resize(512),
        transforms.ToTensor()
    ])
    content_image = content_transform(content_image).unsqueeze(0).to(device)
    style_image = style_transform(style_image).unsqueeze(0).to(device)

    with torch.no_grad():
        content_feats = encoder(content_image, is_test=True)
        style_feats = encoder(style_image, is_test=True)

        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)

        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats

        stylized_image = decoder(stylized_feats)

    return stylized_image


def image_data_uri(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def display_image(image, caption):
    st.html(
        f'<img src="{image_data_uri(image)}" alt="{caption}" '
        'style="display:block;width:100%;height:auto;">'
    )


def save_image(image, path):
    image = image.cpu().clone()
    image = image.squeeze(0)
    image = image.clamp(0, 1)
    image = transforms.ToPILImage()(image)
    image.save(path)


def main():
    st.set_page_config(page_title="Image Makeover", page_icon="🎨", layout="wide")
    st.title("Image Makeover")
    st.caption("Apply a style image to a content image with AdaIN.")

    vgg_path = resolve_checkpoint(
        os.getenv("VGG_CHECKPOINT"),
        [Path("vgg_normalised.pth"), Path("models/vgg_normalised.pth")],
    )
    decoder_path = resolve_checkpoint(
        os.getenv("DECODER_CHECKPOINT"),
        [
            Path("decoder_final.pth"),
            Path("models/decoder.pth"),
            Path("models/decoder_final.pth"),
            Path("experiment/final_exp/decoder_final.pth"),
        ],
    )

    if vgg_path is None:
        st.error("VGG checkpoint not found. Set VGG_CHECKPOINT or place vgg_normalised.pth in the app folder.")
        st.stop()
    if decoder_path is None:
        st.error("Decoder checkpoint not found. Set DECODER_CHECKPOINT or place decoder_final.pth in the app folder.")
        st.stop()

    try:
        encoder, decoder = load_models(vgg_path, decoder_path)
    except Exception as exc:
        st.error(f"Could not load model checkpoints: {exc}")
        st.stop()

    content_upload = st.file_uploader(
        "Content image",
        type=["jpg", "jpeg", "png"],
        key="content",
    )
    style_upload = st.file_uploader(
        "Style image",
        type=["jpg", "jpeg", "png"],
        key="style",
    )
    alpha = st.slider("Style strength", min_value=0.0, max_value=1.0, value=1.0, step=0.05)

    if content_upload and style_upload:
        content_image = Image.open(content_upload).convert("RGB")
        style_image = Image.open(style_upload).convert("RGB")

        col1, col2 = st.columns(2)
        with col1:
            display_image(content_image, "Content")
            st.caption("Content")
        with col2:
            display_image(style_image, "Style")
            st.caption("Style")

        if st.button("Transfer style", type="primary", use_container_width=True):
            with st.spinner("Creating your image..."):
                stylized_image = style_transfer(
                    content_image,
                    style_image,
                    encoder,
                    decoder,
                    alpha,
                    DEVICE,
                )
                output = stylized_image.detach().cpu().clone().squeeze(0).clamp(0, 1)
                pil_output = transforms.ToPILImage()(output)

            st.subheader("Result")
            result_data = image_data_uri(pil_output)
            display_image(pil_output, "Stylized result")
            st.markdown(
                f'<a href="{result_data}" download="stylized.png">Download result</a>',
                unsafe_allow_html=True,
            )
    else:
        st.info("Upload both a content image and a style image to begin.")


if __name__ == "__main__":
    main()