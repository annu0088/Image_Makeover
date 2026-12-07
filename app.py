import base64
import hashlib
from datetime import datetime, timedelta, timezone
from io import BytesIO
from html import escape
import os
from pathlib import Path

import extra_streamlit_components as stx
import streamlit as st
from dotenv import load_dotenv
from PIL import Image
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from database import (
    create_account,
    create_session,
    delete_session,
    get_account,
    get_image_history,
    get_session_username,
    initialize_database,
    save_image_history,
    save_result_history,
    verify_password,
)


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
AUTH_DB = BASE_DIR / ".streamlit" / "auth.db"
SESSION_COOKIE_NAME = "image_makeover_session"
INFERENCE_MAX_SIDE = 256


def resolve_checkpoint(explicit_path, candidates):
    if explicit_path:
        path = Path(explicit_path).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        return path if path.is_file() else None

    for candidate in candidates:
        path = BASE_DIR / candidate
        if path.is_file():
            return path
    return None


@st.cache_resource
def get_database():
    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise RuntimeError(
            "Set MONGODB_URI to your MongoDB Atlas connection string."
        )

    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
        database = client[os.getenv("MONGODB_DATABASE", "image_makeover")]
        initialize_database(database, AUTH_DB)
        return database
    except (PyMongoError, RuntimeError):
        client.close()
        raise


@st.fragment
def get_cookie_manager():
    return stx.CookieManager(key="image-makeover-cookie-manager")


@st.cache_resource
def load_models(vgg_path, decoder_path, device):
    import torch
    torch.set_num_threads(1)
    from utils.models import Decoder, VGGEncoder

    encoder = VGGEncoder(str(vgg_path)).to(device)
    decoder = Decoder().to(device)
    decoder_state = torch.load(str(decoder_path), map_location=device)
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
    import torch
    from torchvision import transforms
    from utils.utils import adaptive_instance_normalization

    content_image = content_image.copy()
    content_image.thumbnail(
        (INFERENCE_MAX_SIDE, INFERENCE_MAX_SIDE),
        Image.Resampling.LANCZOS,
    )
    style_image = style_image.copy()
    style_image.thumbnail(
        (INFERENCE_MAX_SIDE, INFERENCE_MAX_SIDE),
        Image.Resampling.LANCZOS,
    )
    to_tensor = transforms.ToTensor()
    content_image = to_tensor(content_image).unsqueeze(0).to(device)
    style_image = to_tensor(style_image).unsqueeze(0).to(device)

    with torch.inference_mode():
        content_feats = encoder(content_image, is_test=True)
        style_feats = encoder(style_image, is_test=True)

        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)

        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats

        stylized_image = decoder(stylized_feats)

    return stylized_image


def display_image(image, caption):
    preview = image.copy()
    preview.thumbnail((768, 768), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=82, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    safe_caption = escape(caption)
    st.html(
        f'<figure class="image-preview">'
        f'<img src="data:image/jpeg;base64,{encoded}" alt="{safe_caption}">'
        f'<figcaption>{safe_caption}</figcaption></figure>'
    )


def add_visual_style():
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --ink: #f5f3ff;
            --muted: #aaa7c3;
            --panel: rgba(20, 19, 42, .78);
            --line: rgba(198, 185, 255, .18);
        }
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(ellipse at 12% 0%, rgba(107, 67, 219, .22), transparent 40%),
                radial-gradient(ellipse at 95% 35%, rgba(25, 173, 198, .12), transparent 36%),
                #090816;
            color: var(--ink);
            font-family: 'Segoe UI', sans-serif;
        }
        [data-testid="stHeader"], #MainMenu, footer {
            display: none !important;
        }
        [data-testid="stAppViewContainer"]::before {
            content: "";
            position: fixed;
            inset: -100% 0 0;
            pointer-events: none;
            z-index: 0;
            opacity: .58;
            background-image:
                radial-gradient(1.5px 1.5px at 12% 18%, #fff 98%, transparent),
                radial-gradient(1px 1px at 34% 72%, #c9b8ff 98%, transparent),
                radial-gradient(2px 2px at 55% 40%, #fff 98%, transparent),
                radial-gradient(1px 1px at 77% 12%, #93e8ff 98%, transparent),
                radial-gradient(1.5px 1.5px at 90% 82%, #fff 98%, transparent);
            background-size: 270px 290px;
            animation: stardrift 24s linear infinite, twinkle 4s ease-in-out infinite alternate;
        }
        [data-testid="stAppViewContainer"]::after {
            content: "";
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            background:
                linear-gradient(90deg, #ff6bcb, #ffcf70, #7dffa8, #67ddff, #ab83ff, #ff6bcb) left top / 100% 4px no-repeat,
                linear-gradient(90deg, #ff6bcb, #ffcf70, #7dffa8, #67ddff, #ab83ff, #ff6bcb) left bottom / 100% 4px no-repeat,
                linear-gradient(180deg, #ff6bcb, #ffcf70, #7dffa8, #67ddff, #ab83ff, #ff6bcb) left top / 4px 100% no-repeat,
                linear-gradient(180deg, #ff6bcb, #ffcf70, #7dffa8, #67ddff, #ab83ff, #ff6bcb) right top / 4px 100% no-repeat;
            filter: hue-rotate(0deg);
            animation: edge-rainbow 10s linear infinite;
        }
        @keyframes edge-rainbow {
            to { filter: hue-rotate(360deg); }
        }
        @keyframes stardrift {
            to { transform: translateY(290px); }
        }
        @keyframes twinkle {
            from { opacity: .2; }
            to { opacity: .72; }
        }
        .main .block-container {
            position: relative;
            z-index: 1;
            max-width: 1240px;
            padding-top: 4.5rem;
        }
        [data-testid="stMainBlockContainer"]:has(.st-key-app-navbar) {
            padding-top: 5rem;
        }
        .st-key-app-navbar {
            position: fixed !important;
            top: 0 !important;
            left: 0 !important;
            right: 0 !important;
            z-index: 999980 !important;
            box-sizing: border-box;
            width: 100% !important;
            max-width: none !important;
            padding: .55rem max(1.25rem, calc((100vw - 1240px) / 2));
            border: 2px solid transparent;
            border-radius: 0 0 18px 18px;
            background:
                linear-gradient(rgba(9, 8, 22, .96), rgba(9, 8, 22, .96)) padding-box,
                linear-gradient(100deg, #ff6bcb, #ffcf70, #7dffa8, #67ddff, #ab83ff, #ff6bcb) border-box;
            background-size: 100% 100%, 200% 100%;
            backdrop-filter: blur(18px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, .22);
            animation: navbar-rainbow 6s linear infinite;
        }
        @keyframes navbar-rainbow {
            to { background-position: 0 0, 200% 0; }
        }
        .st-key-app-navbar [data-testid="stHorizontalBlock"] {
            align-items: center;
        }
        .nav-brand {
            display: flex;
            align-items: center;
            gap: .75rem;
            min-height: 2.8rem;
        }
        .nav-mark {
            display: grid;
            width: 2.35rem;
            height: 2.35rem;
            place-items: center;
            border: 1px solid rgba(198, 185, 255, .3);
            border-radius: 12px;
            color: #fff;
            background: linear-gradient(135deg, #7548e8, #d653bc);
            font-weight: 800;
        }
        .nav-brand strong {
            display: block;
            color: var(--ink);
            font-size: 1rem;
        }
        .nav-brand small {
            display: block;
            color: var(--muted);
            font-size: .75rem;
            white-space: nowrap;
        }
        .auth-card {
            text-align: center;
            padding: .2rem .25rem .7rem;
        }
        .auth-card h1 {
            font-size: clamp(1.8rem, 4vw, 2.5rem);
        }
        .auth-card p {
            margin: .55rem 0 0;
        }
        .hero {
            position: relative;
            overflow: hidden;
            padding: clamp(1.5rem, 4vw, 2.6rem);
            margin: .5rem 0 1.2rem;
            border: 1px solid var(--line);
            border-radius: 28px;
            background: linear-gradient(120deg, rgba(28, 25, 59, .93), rgba(19, 24, 47, .78));
            box-shadow: 0 24px 80px rgba(0, 0, 0, .28);
        }
        .hero::after {
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            bottom: 0;
            height: 3px;
            background: linear-gradient(90deg, #ff6bcb, #ffcf70, #7dffa8, #67ddff, #ab83ff, #ff6bcb);
            background-size: 200% 100%;
            animation: rainbowflow 6s linear infinite;
        }
        @keyframes rainbowflow {
            to { background-position: 200% 0; }
        }
        .hero h1, .login-card h1, .auth-card h1 {
            margin: 0;
            font-family: 'Segoe UI', sans-serif;
            font-size: clamp(2.2rem, 6vw, 4rem);
            line-height: 1.08;
            letter-spacing: -.055em;
            background: linear-gradient(100deg, #fff 10%, #f5b5ff 43%, #9deaff 77%, #fff 100%);
            background-clip: text;
            -webkit-background-clip: text;
            color: transparent;
        }
        .hero p, .login-card p, .auth-card p {
            color: var(--muted);
            margin: .8rem 0 0;
            font-size: 1.05rem;
        }
        .hero .eyebrow {
            margin: 0 0 .65rem;
            color: #d3b8ff;
            font-size: .75rem;
            font-weight: 700;
            letter-spacing: .16em;
        }
        .section-heading {
            margin: 1.5rem 0 1rem;
            text-align: center;
        }
        .section-heading h2 {
            margin-bottom: .35rem;
            color: var(--ink);
            font-size: clamp(1.45rem, 3vw, 2rem);
        }
        .section-heading p {
            margin: 0;
            color: var(--muted);
        }
        .upload-card h3 {
            margin: 0;
            color: var(--ink);
            font-size: 1.15rem;
        }
        .upload-card .step {
            display: inline-flex;
            width: 2rem;
            height: 2rem;
            align-items: center;
            justify-content: center;
            margin-right: .55rem;
            border: 1px solid var(--line);
            border-radius: 50%;
            color: #dfc7ff;
            background: rgba(130, 85, 220, .18);
            font-size: .8rem;
        }
        .session-card {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 1rem;
            color: var(--muted);
        }
        .session-card p {
            margin: 0;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid transparent;
            border-radius: 20px;
            background:
                linear-gradient(var(--panel), var(--panel)) padding-box,
                linear-gradient(120deg, #ff6bcb, #ffcf70, #7dffa8, #67ddff, #ab83ff, #ff6bcb) border-box;
            background-size: 100% 100%, 200% 100%;
            animation: container-rainbow 10s linear infinite;
        }
        @keyframes container-rainbow {
            to { background-position: 0 0, 200% 0; }
        }
        [data-testid="stWidgetLabel"] p,
        [data-testid="stSlider"] label {
            color: var(--ink);
        }
        [data-testid="stTextInput"] input {
            color: var(--ink);
            background: rgba(15, 14, 33, .85);
            border-color: var(--line);
        }
        [data-baseweb="select"] > div {
            color: var(--ink);
            background: rgba(15, 14, 33, .85);
            border-color: var(--line);
        }
        [data-testid="stFileUploader"] section {
            background: rgba(15, 14, 33, .55);
            border-color: var(--line);
        }
        .image-preview {
            width: 100%;
            margin: 0;
        }
        .image-preview img {
            display: block;
            width: 100%;
            max-height: 520px;
            object-fit: contain;
            border: 1px solid rgba(220, 210, 255, .14);
            border-radius: 16px;
            background: rgba(15, 14, 33, .85);
            transition: transform .28s ease, box-shadow .28s ease, border-color .28s ease;
        }
        .image-preview img:hover {
            transform: translateY(-4px) scale(1.015);
            border-color: rgba(180, 143, 255, .75);
            box-shadow: 0 14px 34px rgba(119, 73, 255, .25);
        }
        .image-preview figcaption {
            padding: .55rem .15rem .8rem;
            color: var(--muted);
            text-align: center;
            font-size: .9rem;
        }
        [data-testid="stButton"] button[kind="primary"],
        [data-testid="stFormSubmitButton"] button,
        [data-testid="stDownloadButton"] button {
            border: 0;
            border-radius: 13px;
            color: #fff;
            font-weight: 700;
            background: linear-gradient(105deg, #7548e8, #b34dd8 55%, #e35eac);
            box-shadow: 0 8px 26px rgba(160, 76, 222, .25);
            transition: transform .2s ease, box-shadow .2s ease, filter .2s ease;
        }
        [data-testid="stButton"] button:not([kind="primary"]) {
            border: 1px solid var(--line);
            border-radius: 13px;
            color: var(--ink);
            background: rgba(35, 32, 68, .75);
            transition: transform .2s ease, border-color .2s ease;
        }
        [data-testid="stButton"] button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] button:hover,
        [data-testid="stDownloadButton"] button:hover {
            transform: translateY(-2px);
            filter: brightness(1.12);
            box-shadow: 0 12px 32px rgba(185, 83, 239, .4);
        }
        [data-testid="stButton"] button:not([kind="primary"]):hover {
            transform: translateY(-2px);
            border-color: rgba(180, 143, 255, .75);
        }
        [data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] {
            color: var(--muted);
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: .01ms !important;
                animation-iteration-count: 1 !important;
                scroll-behavior: auto !important;
                transition-duration: .01ms !important;
            }
        }
        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"]:has(.st-key-app-navbar) {
                padding-top: 5rem;
            }
            .st-key-app-navbar {
                padding-right: 1rem;
                padding-left: 1rem;
            }
            .st-key-upload-grid [data-testid="stHorizontalBlock"] {
                flex-direction: column;
            }
            .st-key-upload-grid [data-testid="column"] {
                width: 100% !important;
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def login_gate(database, cookie_manager):
    token = cookie_manager.get(cookie=SESSION_COOKIE_NAME)
    if token:
        username = get_session_username(database, token)
        if username:
            st.session_state.authenticated = True
            st.session_state.username = username
            return True
        cookie_manager.delete(cookie=SESSION_COOKIE_NAME)
        st.session_state.pop("authenticated", None)
        st.session_state.pop("username", None)
    elif st.session_state.get("authenticated", False):
        return True

    account = get_account(database)
    columns = st.columns([1, 1.2, 1])
    with columns[1]:
        sign_in_tab, create_account_tab = st.tabs(["Sign in", "Create account"])
        with sign_in_tab:
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="auth-card">
                        <h1>Welcome to Image Makeover</h1>
                        <p>Sign in to turn your photos into something extraordinary.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if account is None:
                    st.info("No account yet. Create one using the Create account tab.")
                else:
                    if st.session_state.pop("account_created", False):
                        st.success("Account created. Sign in to continue.")

                    with st.form("login_form", border=False):
                        username = st.text_input("Username")
                        password = st.text_input("Password", type="password")
                        submitted = st.form_submit_button(
                            "Sign in",
                            type="primary",
                            width="stretch",
                        )

                    if submitted:
                        if verify_password(account, username.strip(), password):
                            token = create_session(database, account["username"])
                            cookie_manager.set(
                                SESSION_COOKIE_NAME,
                                token,
                                expires_at=datetime.now(timezone.utc)
                                + timedelta(days=3650),
                                secure=str(getattr(st.context, "url", "")).startswith(
                                    "https://"
                                ),
                                same_site="lax",
                            )
                            st.session_state.authenticated = True
                            st.session_state.username = account["username"]
                            st.rerun()
                        st.error("Incorrect username or password.")

        with create_account_tab:
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="auth-card">
                        <h1>Create your account</h1>
                        <p>Set up your private sign-in to start creating photo makeovers.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.form("create_account_form", border=False):
                    username = st.text_input("Choose a username")
                    password = st.text_input("Create a password", type="password")
                    confirm_password = st.text_input("Confirm password", type="password")
                    submitted = st.form_submit_button(
                        "Create account",
                        type="primary",
                        width="stretch",
                    )

                if submitted:
                    if account is not None:
                        st.info("An account already exists for this app. Use the Sign in tab.")
                    else:
                        username = username.strip()
                        if not username:
                            st.error("Enter a username.")
                        elif len(password) < 12:
                            st.error("Choose a password with at least 12 characters.")
                        elif password != confirm_password:
                            st.error("The passwords do not match.")
                        else:
                            try:
                                created = create_account(database, username, password)
                            except PyMongoError as exc:
                                st.error(f"Could not create the account: {exc}")
                            else:
                                if created:
                                    st.session_state.account_created = True
                                    st.rerun()
                                st.error(
                                    "An account already exists for this app. Please sign in."
                                )
    return False


def upload_image(database, username, label, key, kind):
    uploaded = st.file_uploader(
        f"{label} image",
        type=["jpg", "jpeg", "png"],
        key=key,
    )
    if uploaded is None:
        return None

    try:
        with Image.open(BytesIO(uploaded.getvalue())) as image:
            image.load()
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            converted = image.convert("RGB")
            st.caption(
                f"Selected: {uploaded.name} ({converted.width} x {converted.height})"
            )
            upload_id = getattr(uploaded, "file_id", None)
            if upload_id is None:
                upload_id = hashlib.sha256(uploaded.getvalue()).hexdigest()
            upload_id = str(upload_id)
            session_key = f"history_upload_{kind}"
            if st.session_state.get(session_key) != upload_id:
                try:
                    save_image_history(
                        database,
                        username,
                        kind,
                        converted,
                        uploaded.name,
                        upload_id,
                    )
                except PyMongoError as exc:
                    st.error(f"Could not save this image to your history: {exc}")
                else:
                    st.session_state[session_key] = upload_id
            return converted
    except (OSError, ValueError) as exc:
        st.error(f"Could not read the selected {label.lower()} image: {exc}")
        return None


def display_image_history(database, username):
    show_history_key = "show_image_history"
    if st.button(
        "Hide image history" if st.session_state.get(show_history_key) else "Show image history",
        key="toggle-image-history",
    ):
        st.session_state[show_history_key] = not st.session_state.get(
            show_history_key, False
        )

    if not st.session_state.get(show_history_key):
        return

    st.subheader("Your image history")
    try:
        records = get_image_history(database, username)
    except PyMongoError as exc:
        st.error(f"Could not load your image history: {exc}")
        return

    if not records:
        st.info("Uploaded images and makeovers will appear here.")
        return

    for record in records:
        history_image = Image.open(
            BytesIO(bytes(record["image_data"]))
        ).convert("RGB")
        display_image(
            history_image,
            f"{record['kind'].title()}: {record['filename']}",
        )
        created_at = record["created_at"]
        st.caption(created_at.strftime("%Y-%m-%d %H:%M UTC"))


def main():
    st.set_page_config(page_title="Image Makeover", page_icon="🎨", layout="wide")
    add_visual_style()
    try:
        database = get_database()
        cookie_manager = get_cookie_manager()
        authenticated = login_gate(database, cookie_manager)
    except (RuntimeError, PyMongoError) as exc:
        st.error(f"Database connection failed. Check MONGODB_URI: {exc}")
        st.stop()

    if not authenticated:
        st.stop()

    with st.container(key="app-navbar"):
        brand_column, action_column = st.columns([5, 1.2], vertical_alignment="center")
        with brand_column:
            st.markdown(
                """
                <div class="nav-brand">
                    <span class="nav-mark">IM</span>
                    <div><strong>Image Makeover</strong><small>AI creative studio</small></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with action_column:
            if st.button("Sign out", width="stretch"):
                token = cookie_manager.get(cookie=SESSION_COOKIE_NAME)
                try:
                    delete_session(database, token)
                except PyMongoError as exc:
                    st.error(f"Could not revoke this sign-in session: {exc}")
                else:
                    if token:
                        cookie_manager.delete(cookie=SESSION_COOKIE_NAME)
                    st.session_state.pop("authenticated", None)
                    st.session_state.pop("username", None)
                    st.rerun()

    st.markdown(
        """
        <div class="section-heading">
            <h2>Create your artwork</h2>
            <p>Upload a photo and an artwork to blend their visual styles.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="upload-grid"):
        content_column, style_column = st.columns(2, gap="large")
        with content_column:
            with st.container(border=True):
                st.markdown(
                    '<div class="upload-card"><h3><span class="step">01</span>Content photo</h3></div>',
                    unsafe_allow_html=True,
                )
                st.caption("The photo you want to transform.")
                content_image = upload_image(
                    database,
                    st.session_state.username,
                    "Content",
                    "content",
                    "content",
                )
                if content_image:
                    display_image(content_image, "Content photo")

        with style_column:
            with st.container(border=True):
                st.markdown(
                    '<div class="upload-card"><h3><span class="step">02</span>Style artwork</h3></div>',
                    unsafe_allow_html=True,
                )
                st.caption("The artwork whose colours and textures you want to apply.")
                style_image = upload_image(
                    database,
                    st.session_state.username,
                    "Style",
                    "style",
                    "style",
                )
                if style_image:
                    display_image(style_image, "Style artwork")

    with st.container(border=True):
        alpha = st.slider("Style strength", min_value=0.0, max_value=1.0, value=1.0, step=0.05)

    display_image_history(database, st.session_state.username)

    if content_image and style_image:
        vgg_path = resolve_checkpoint(
            os.getenv("VGG_CHECKPOINT"),
            [
                Path("private_models/vgg_normalised.pth"),
                Path("vgg_normalised.pth"),
                Path("models/vgg_normalised.pth"),
            ],
        )
        decoder_path = resolve_checkpoint(
            os.getenv("DECODER_CHECKPOINT"),
            [
                Path("private_models/decoder.pth"),
                Path("decoder_final.pth"),
                Path("models/decoder.pth"),
                Path("models/decoder_final.pth"),
                Path("experiment/final_exp/decoder_final.pth"),
            ],
        )
        if vgg_path is None:
            st.warning(
                "The VGG checkpoint is missing from this deployment. Add "
                "vgg_normalised.pth to the deployed files or set VGG_CHECKPOINT."
            )
        if decoder_path is None:
            st.warning(
                "The decoder checkpoint is missing from this deployment. Add "
                "decoder.pth to the deployed files or set DECODER_CHECKPOINT."
            )

        action_columns = st.columns([1, 2, 1])
        with action_columns[1]:
            create_artwork = st.button("Create my makeover", type="primary", width="stretch")
        if create_artwork:
            if vgg_path is None:
                st.error(
                    "VGG checkpoint is missing. Add vgg_normalised.pth to the "
                    "deployment or set VGG_CHECKPOINT to its deployed file path."
                )
                st.stop()
            if decoder_path is None:
                st.error(
                    "Decoder checkpoint is missing. Add decoder.pth to the "
                    "deployment or set DECODER_CHECKPOINT to its deployed file path."
                )
                st.stop()

            with st.spinner("Creating your image..."):
                try:
                    import torch
                    from torchvision import transforms

                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    encoder, decoder = load_models(vgg_path, decoder_path, device)
                    stylized_image = style_transfer(
                        content_image,
                        style_image,
                        encoder,
                        decoder,
                        alpha,
                        device,
                    )
                    output = stylized_image.detach().cpu().clone().squeeze(0).clamp(0, 1)
                    pil_output = transforms.ToPILImage()(output)
                except Exception as exc:
                    st.error(f"Could not create the makeover: {exc}")
                    st.stop()

            try:
                save_result_history(
                    database,
                    st.session_state.username,
                    pil_output,
                )
            except PyMongoError as exc:
                st.error(f"Could not save this makeover to your history: {exc}")

            st.markdown(
                """
                <div class="section-heading">
                    <h2>Your finished artwork</h2>
                    <p>Preview and download your transformed image.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                display_image(pil_output, "Your finished artwork")
                download_buffer = BytesIO()
                pil_output.save(download_buffer, format="PNG")
                st.download_button(
                    "Download your makeover",
                    data=download_buffer.getvalue(),
                    file_name="image-makeover.png",
                    mime="image/png",
                    width="stretch",
                )
    else:
        st.info("Upload both images above to enable your makeover.")


if __name__ == "__main__":
    main()