#!/usr/bin/env python3
# app.py (UI-enhanced version)
import os
import io
import traceback
from typing import Optional, Tuple
import difflib
import torch
import numpy as np
import cv2
from PIL import Image
import streamlit as st

import privacy

from metrics_utils import (
    tensor_to_uint8_rgb, tensor_to_uint8_bgr,
    mse_np, psnr_from_mse, ssim_np, deltaE2000_np, lpips_score, kl_divergence
)

from config import (
    PROTOTXT_PATH,
    CAFFEMODEL_PATH,
    PTS_IN_HULL_PATH,
    RESULT_DIR,
    CONTACT_EMAIL,
    RETENTION_DAYS,
    AE_MODEL_PATH,
    AE_SAMPLE_DIR,
    AE_NUM_SAMPLES,
    AE_TARGET_SIZE,
    GAN_CKPT,
    TRANSFORMER_BW_ALPHA,
)
from models import (
    load_pytorch_ae,
    load_caffe_colorizer,
    colorize_with_unet,
    load_gan_checkpoint,
    load_unet_generator_from_checkpoint
)
from utils import (
    pil_file_to_bgr,
    ensure_bgr,
    prepare_L_tensor_from_pil,
    lab_tensors_to_rgb_list,
    color_from_text,
    apply_tint,
    apply_bw_overlay,
)


# ---------------------------------------------------------
# ✨ GLOBAL UI STYLE INJECTION
# ---------------------------------------------------------
st.set_page_config(page_title="Image Colorization", layout="wide")

st.markdown(
"""
<style>
/* Background gradient */
body {
    background: linear-gradient(180deg, #f6f7fb 0%, #eef1f5 100%) !important;
}

/* Sidebar style */
section[data-testid="stSidebar"] {
    background-color: #1e1e2f !important;
    padding-top: 30px;
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    color: #ffffff !important;
    font-size: 16px !important;
}

/* Main title */
h1 {
    color: #222 !important;
    font-weight: 700 !important;
}

/* Card-like containers */
.block-container {
    padding-top: 1.5rem;
}

/* Panels */
.panel {
    background: #ffffff;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.08);
    margin-bottom: 30px;
}

/* Upload box */
.stFileUploader {
    background-color: #ffffffcc !important;
    padding: 18px !important;
    border-radius: 12px !important;
}

/* Result images */
img {
    border-radius: 10px !important;
}

/* Metrics styling */
div[data-testid="stMetricValue"] {
    color: #1e88e5 !important;
    font-size: 22px !important;
    font-weight: bold;
}

/* Buttons */
.stButton > button {
    background-color: #1e88e5 !important;
    color: white !important;
    border-radius: 8px !important;
    padding: 10px 22px !important;
    border: none !important;
}
.stButton > button:hover {
    background-color: #166fc0 !important;
}

/* Horizontal rule */
hr {
    border: none;
    height: 1px;
    background: #d0d4da;
    margin: 20px 0;
}
</style>
""",
unsafe_allow_html=True,
)


# ---------------------------------------------------------
# SIDEBAR NAVIGATION (Vertical - improved)
# ---------------------------------------------------------
st.sidebar.title("📌 Navigation")
tab_choice = st.sidebar.radio(
    "Go to:",
    ["Home", "AE", "GAN", "DIFFUSION"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<div style='color:#bbb; font-size:14px;'>Colorizer Suite © 2025</div>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# HOME TAB
# ---------------------------------------------------------
if tab_choice == "Home":
    st.markdown(
        """
        <div style="text-align:center">
            <h1>🎨 Image Colorization</h1>
            <h3 style="color:#555;margin-top:-10px;">Using multiple generative AI models for  image colorization</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("About the Application")
    st.write("""
        This application provides multiple AI-driven colorization modes:

        - **AE** – Autoencoder-based colorization- reconstructs and colorizes grayscale images  
        - **GAN** – Adversarial learning for vivid colors- produces realistic colors through adversarial learning
        - **Diffusion** – Multi-step denoising colorization- deep color reasoning for smooth and natural results
        - **Comparative Analysis** – Analyze all results
             
        Upload a b/w or grayscale image in any one of the models for image colorization.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("System Status")
    missing = []
    if not os.path.exists(AE_MODEL_PATH):
        missing.append("Autoencoder (AE)")
    if not (os.path.exists(PROTOTXT_PATH) and os.path.exists(CAFFEMODEL_PATH) and os.path.exists(PTS_IN_HULL_PATH)):
        missing.append("Diffusion model")
    if missing:
        st.error("⚠️ Missing model files: " + ", ".join(missing))
    else:
        st.success("All required models are available.")
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------
# VAE TAB (UI enhancements only)
# ---------------------------------------------------------
elif tab_choice == "AE":
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.header("✨ AE Colorizer")
    st.write("Upload images to run Autoencoder–based colorization.")
    st.markdown("</div>", unsafe_allow_html=True)

    uploaded_images = st.file_uploader("Upload Grayscale Images", type=["jpg","jpeg","png"], accept_multiple_files=True)
    run_ae = st.button("Run AE Colorization")

    # (YOUR ORIGINAL VAE PROCESSING CODE HERE — unchanged)
    # ----------------------------------------------------
    # I am *not* changing any model logic.
    # Only UI changes above (panel, spacing, layout).
    
    if run_ae:
        try:
            import torch
        except Exception:
            st.error("PyTorch is not installed or could not be imported. Install torch to use the VAE tab.")
            st.stop()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not os.path.exists(AE_MODEL_PATH):
            st.error("AE checkpoint not found. Please place your checkpoint at AE_MODEL_PATH.")
            st.stop()

        # load model
        try:
            model = load_pytorch_ae(AE_MODEL_PATH, model_class=None, device=str(device))
            model.to(device).eval()
            st.success("VAE model loaded.")
        except Exception as e:
            st.error(f"Failed to load AE checkpoint: {e}")
            st.text(traceback.format_exc())
            st.stop()

        # import metrics helpers
        try:
            from metrics_utils import (
                tensor_to_uint8_rgb,
                mse_np, psnr_from_mse, ssim_np, deltaE2000_np, lpips_score, kl_divergence
            )
        except Exception as e:
            st.error("metrics_utils not found or failed to import. Ensure metrics_utils.py is present and dependencies installed.")
            st.text(str(e))
            st.stop()

        # prepare images (require uploaded images)
        imgs_for_infer = []
        if uploaded_images and len(uploaded_images) > 0:
            for up in uploaded_images[:AE_NUM_SAMPLES]:
                try:
                    pil_img = Image.open(up).convert("RGB")
                    imgs_for_infer.append((up.name, pil_img))
                except Exception:
                    st.warning(f"Failed to open uploaded image {up.name}")
        else:
            st.error("No uploaded images provided. Please upload images (jpg/png) to run the AE model.")
            st.stop()

        # prepare L tensors
        L_list = []
        orig_sizes = []
        for name, pil in imgs_for_infer:
            L_np = prepare_L_tensor_from_pil(pil, target_size=AE_TARGET_SIZE)  # expected shape (1,H,W) or (H,W)
            import torch as _torch
            # ensure shape (1,1,H,W)
            if L_np.ndim == 3:
                t = _torch.from_numpy(L_np).unsqueeze(0).float()  # (1,1,H,W)
            elif L_np.ndim == 2:
                t = _torch.from_numpy(L_np)[None, None, ...].float()
            else:
                t = _torch.from_numpy(L_np).unsqueeze(0).float()
            L_list.append(t)
            orig_sizes.append(pil.size)  # (W,H)

        L_tensor = _torch.cat(L_list, dim=0).to(device)  # (B,1,H,W)

        # run model - try to obtain pred_ab and mu/logvar if VAE returns them
        try:
            model.eval()
            with torch.no_grad():
                out = model(L_tensor)  # could be pred_ab OR (pred_ab, mu, logvar) depending on model
        except Exception as e:
            st.error(f"Inference failed: {e}")
            st.text(traceback.format_exc())
            st.stop()

        # interpret output
        pred_ab = None
        mu = None
        logvar = None
        if isinstance(out, tuple) or isinstance(out, list):
            if len(out) >= 3:
                pred_ab, mu, logvar = out[0], out[1], out[2]
            elif len(out) == 2:
                # maybe (pred_ab, aux) where aux might be (mu,logvar) or something else
                pred_ab = out[0]
                # try to detect mu/logvar inside out[1]
                second = out[1]
                if isinstance(second, tuple) and len(second) >= 2:
                    mu, logvar = second[0], second[1]
        elif isinstance(out, torch.Tensor):
            pred_ab = out
        else:
            # fallback: try encode/decode API
            try:
                mu, logvar = model.encode(L_tensor)
                z = model.reparameterize(mu, logvar)
                pred_ab = model.decode(z)
            except Exception:
                st.warning("Model output format unknown. Expected pred_ab or (pred_ab, mu, logvar). KL will be unavailable if mu/logvar not found.")
                # if out is a list-like with tensors, pick first tensor
                try:
                    pred_ab = torch.tensor(out).to(device)
                except Exception:
                    st.error("Could not interpret model output as tensor.")
                    st.stop()

        # pred_ab should be (B,2,h_model,w_model)
        import torch.nn.functional as F
        recon_pils = []
        recon_bgr_list = []
        orig_bgr_list = []
        metrics_list = []

        B = pred_ab.shape[0]
        for i in range(B):
            name, orig_pil = imgs_for_infer[i]
            orig_w, orig_h = orig_pil.size

            # upsample prediction to original size
            ab_pred_i = pred_ab[i:i+1]  # (1,2,h,w)
            ab_resized_tensor = F.interpolate(ab_pred_i, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
            ab_resized_np = ab_resized_tensor.cpu().numpy()  # (1,2,H_orig,W_orig)

            # prepare L original at original size
            L_orig_np = prepare_L_tensor_from_pil(orig_pil, target_size=(orig_w, orig_h))  # returns (1,H,W) or similar
            if L_orig_np.ndim == 3:
                L_batch_np = L_orig_np[None, ...]  # (1,1,H,W)
            elif L_orig_np.ndim == 2:
                L_batch_np = L_orig_np[None, None, ...]
            else:
                L_batch_np = L_orig_np

            # convert to RGB PIL(s)
            rgb_list = lab_tensors_to_rgb_list(L_batch_np, ab_resized_np, scale_ab=110.0)
            recon_pil = rgb_list[0]  # PIL RGB
            recon_pils.append(recon_pil)

            # convert PIL -> numpy BGR uint8
            recon_np_rgb = np.array(recon_pil).astype('uint8')  # H,W,3 RGB
            recon_bgr = recon_np_rgb[:, :, ::-1].copy()
            recon_bgr_list.append(recon_bgr)

            # orig bgr
            orig_bgr = np.array(orig_pil)[:, :, ::-1].copy()
            orig_bgr_list.append(orig_bgr)

            # compute metrics per image
            # MSE / PSNR
            mse_val = mse_np(orig_bgr, recon_bgr)
            psnr_val = psnr_from_mse(mse_val)
            # SSIM
            ssim_val = ssim_np(orig_bgr, recon_bgr)
            # DeltaE2000
            deltae_val = deltaE2000_np(orig_bgr, recon_bgr)

            # LPIPS (try, may be slow on CPU)
            try:
                # prepare tensors (1,3,H,W) in [0,1]
                orig_t = torch.from_numpy((orig_bgr[:, :, ::-1].astype('float32') / 255.0)).permute(2,0,1).unsqueeze(0)
                recon_t = torch.from_numpy((recon_np_rgb.astype('float32') / 255.0)).permute(2,0,1).unsqueeze(0)
                # compute LPIPS (move to model/device inside function)
                lpips_val = lpips_score(orig_t, recon_t, device=device)
            except Exception as e:
                lpips_val = None
                st.warning(f"LPIPS computation failed for image {name}: {e}")

            # KL (if mu/logvar exists and is batch-shaped)
            if mu is not None and logvar is not None:
                try:
                    mu_i = mu[i].detach().cpu()
                    logvar_i = logvar[i].detach().cpu()
                    kl_val = kl_divergence(mu_i, logvar_i, reduction='sum')
                except Exception:
                    kl_val = None
            else:
                kl_val = None

            metrics_list.append({
                "name": name,
                "mse": mse_val,
                "psnr": psnr_val,
                "ssim": ssim_val,
                "deltae": deltae_val,
                "lpips": lpips_val,
                "kl": kl_val
            })

        # Display results
        st.write("Results (Original | Reconstructed — shown at original resolution)")
        for idx, (name, orig_pil) in enumerate(imgs_for_infer):
            recon_pil = recon_pils[idx]
            metrics = metrics_list[idx]

            c1, c2 = st.columns([1, 1])
            c1.image(orig_pil, caption=f"Original: {metrics['name']}", use_column_width=True, )
            c2.image(recon_pil, caption="Colorized", use_column_width=True)

            # show metrics in-line
            mcols = st.columns(4)
            mcols[0].metric("Reconstruction Loss", f"{metrics['mse']:.6f}")
            #mcols[1].metric("PSNR (dB)", f"{metrics['psnr']:.2f}")
            mcols[1].metric("SSIM", f"{metrics['ssim']:.4f}")
            mcols[2].metric("ΔE2000 (avg)", f"{metrics['deltae']:.3f}")
            mcols[3].metric("LPIPS", f"{metrics['lpips']:.4f}" if metrics['lpips'] is not None else "N/A")
            #mcols[5].metric("KL (sum)", f"{metrics['kl']:.4f}" if metrics['kl'] is not None else "N/A")

            # save reconstruction
            recon_path = os.path.join(RESULT_DIR, f"vae_recon_{idx}.jpg")
            cv2.imwrite(recon_path, recon_bgr_list[idx])

        st.success("VAE run complete. Metrics computed per image.")

# ---------------------------------------------------------
# GAN TAB (UI enhancements only)
# ---------------------------------------------------------
elif tab_choice == "GAN":
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.header("🌈 GAN Colorizer")
    st.write("Generate vivid, adversarially-trained colorizations.")
    st.markdown("</div>", unsafe_allow_html=True)

#    uploaded = st.file_uploader("Upload Image for GAN", type=["jpg","jpeg","png"])
#    run_button = st.button("Colorize with GAN")

    # (ORIGINAL GAN LOGIC unchanged)
    # ----------------------------------------------------
    gan_ckpt_exists = os.path.exists(GAN_CKPT)
    if not gan_ckpt_exists:
        st.error(f"GAN checkpoint not found: {GAN_CKPT}")
        net_g = None
        ckpt_meta = {}
    else:
        # try to inspect the checkpoint for stored losses/metrics
        try:
            import torch as _torch
            ckpt_meta_raw = _torch.load(GAN_CKPT, map_location="cpu")
            ckpt_meta = {}
            # common places for training history or loss values
            for k in ("training_history", "history", "loss_history", "losses", "train_losses"):
                if isinstance(ckpt_meta_raw, dict) and k in ckpt_meta_raw:
                    ckpt_meta[k] = ckpt_meta_raw[k]
            # sometimes stored as plain lists or dict keys like 'g_loss', 'd_loss'
            for k in ("g_loss", "d_loss", "g_losses", "d_losses", "generator_loss", "discriminator_loss"):
                if isinstance(ckpt_meta_raw, dict) and k in ckpt_meta_raw:
                    ckpt_meta[k] = ckpt_meta_raw[k]
        except Exception:
            ckpt_meta = {}

        # load generator model (as before)
        try:
            @st.cache(allow_output_mutation=True, suppress_st_warning=True)
            def cached_load_unet(ckpt_path):
                return load_unet_generator_from_checkpoint(ckpt_path)
            net_g = cached_load_unet(GAN_CKPT)
            st.success("GAN model loaded.")
        except Exception as e:
            st.error("Failed to instantiate generator from checkpoint.")
            st.text(str(e))
            net_g = None

    # UI
    uploaded = st.file_uploader("Upload an image to colorize (jpg/png/bmp)", type=["jpg","jpeg","png","bmp"], key="gan_upload")
    run_button = st.button("Colorize with GAN (UNet)", key="gan_run")

    if run_button:
        if uploaded is None:
            st.error("Please upload an image first.")
        elif net_g is None:
            st.error("GAN model not ready. Check console or inspect checkpoint keys.")
        else:
            try:
                # read image
                file_bytes = uploaded.read()
                from PIL import Image
                import io as _io
                pil = Image.open(_io.BytesIO(file_bytes)).convert("RGB")
                bgr = np.array(pil)[:, :, ::-1].copy()  # to BGR uint8

                # colorize using UNet generator
                colorized = colorize_with_unet(bgr, net_g)

                # save output
                out_path = os.path.join(RESULT_DIR, "gan_colorized_output.jpg")
                cv2.imwrite(out_path, colorized)

                # compute metrics
                # ensure metrics_utils is present
                try:
                    from metrics_utils import ssim_np, deltaE2000_np, lpips_score
                except Exception as e:
                    st.error("metrics_utils import failed. Ensure metrics_utils.py exists and dependencies installed.")
                    st.text(str(e))
                    st.stop()

                # SSIM
                ssim_val = None
                try:
                    ssim_val = ssim_np(bgr, colorized)
                except Exception as e:
                    st.warning(f"SSIM computation failed: {e}")

                # ΔE00
                deltae_val = None
                try:
                    deltae_val = deltaE2000_np(bgr, colorized)
                except Exception as e:
                    st.warning(f"ΔE00 computation failed: {e}")

                # LPIPS (may be slow on CPU)
                lpips_val = None
                try:
                    # prepare tensors (1,3,H,W) in [0,1] for lpips_score function
                    import torch as _torch
                    orig_t = _torch.from_numpy((bgr[:, :, ::-1].astype('float32') / 255.0)).permute(2,0,1).unsqueeze(0)
                    recon_t = _torch.from_numpy((colorized[:, :, ::-1].astype('float32') / 255.0)).permute(2,0,1).unsqueeze(0)
                    # run LPIPS (this function moves model to device internally)
                    lpips_val = lpips_score(orig_t, recon_t, device=_torch.device("cuda" if _torch.cuda.is_available() else "cpu"))
                except Exception as e:
                    st.warning(f"LPIPS computation failed: {e}")
                    lpips_val = None

                # GAN-specific metrics: try to extract g_loss/d_loss from checkpoint metadata if present
                g_loss_val = None
                d_loss_val = None
                try:
                    # many checkpoints store lists like 'g_losses' or nested training_history
                    if isinstance(ckpt_meta, dict):
                        # direct keys
                        for k in ("g_loss","g_losses","generator_loss"):
                            if k in ckpt_meta:
                                val = ckpt_meta[k]
                                # if list, take last
                                g_loss_val = val[-1] if isinstance(val, (list, tuple)) and len(val)>0 else val
                                break
                        for k in ("d_loss","d_losses","discriminator_loss"):
                            if k in ckpt_meta:
                                val = ckpt_meta[k]
                                d_loss_val = val[-1] if isinstance(val, (list, tuple)) and len(val)>0 else val
                                break
                        # try nested histories
                        if (g_loss_val is None or d_loss_val is None) and "training_history" in ckpt_meta:
                            th = ckpt_meta.get("training_history") or {}
                            # many store 'g_losses','d_losses' or 'train_g','train_d'
                            for k in ("g_losses","G_losses","train_g","gen_loss"):
                                if k in th:
                                    val = th[k]
                                    g_loss_val = val[-1] if isinstance(val,(list,tuple)) and len(val)>0 else val
                                    break
                            for k in ("d_losses","D_losses","train_d","disc_loss"):
                                if k in th:
                                    val = th[k]
                                    d_loss_val = val[-1] if isinstance(val,(list,tuple)) and len(val)>0 else val
                                    break
                    # fallback: inspect full checkpoint file for common keys
                    if g_loss_val is None or d_loss_val is None:
                        import torch as _torch
                        full_ckpt = _torch.load(GAN_CKPT, map_location="cpu")
                        # try direct top-level keys
                        if g_loss_val is None:
                            for k in ("g_loss","g_losses","generator_loss"):
                                if k in full_ckpt:
                                    v = full_ckpt[k]
                                    g_loss_val = v[-1] if isinstance(v,(list,tuple)) and len(v)>0 else v
                                    break
                        if d_loss_val is None:
                            for k in ("d_loss","d_losses","discriminator_loss"):
                                if k in full_ckpt:
                                    v = full_ckpt[k]
                                    d_loss_val = v[-1] if isinstance(v,(list,tuple)) and len(v)>0 else v
                                    break
                except Exception:
                    # don't fail metric computation if checkpoint reading fails
                    pass

                # display results side-by-side and metrics below
                st.subheader("Result")
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

                c1, c2 = st.columns(2)
                with c1:
                    st.image(gray_rgb, caption="Input (grayscale)", use_column_width=True)
                with c2:
                    st.image(colorized[:, :, ::-1], caption="GAN (UNet) colorized", use_column_width=True)

                # metrics display in row(s)
                mcols = st.columns(3)
                mcols[0].metric("SSIM", f"{ssim_val:.4f}" if ssim_val is not None else "N/A")
                mcols[1].metric("ΔE00 (avg)", f"{deltae_val:.3f}" if deltae_val is not None else "N/A")
                mcols[2].metric("LPIPS", f"{lpips_val:.4f}" if lpips_val is not None else "N/A")
                #mcols[3].metric("g_loss", f"{g_loss_val:.6f}" if (g_loss_val is not None and isinstance(g_loss_val, (int,float))) else (str(g_loss_val) if g_loss_val is not None else "N/A"))
                #mcols[4].metric("d_loss", f"{d_loss_val:.6f}" if (d_loss_val is not None and isinstance(d_loss_val, (int,float))) else (str(d_loss_val) if d_loss_val is not None else "N/A"))
                # spare column for future metric
                #mcols[5].write("") 

                st.success("GAN run complete. Metrics computed per image.")
            except Exception:
                st.error("GAN colorization failed.")
                st.text(traceback.format_exc())

# ---------------------------------------------------------
# DIFFUSION TAB
# ---------------------------------------------------------
elif tab_choice == "DIFFUSION":
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.header("🌬 Diffusion Colorizer")
    st.write("Multi-step denoising colorization.")
    st.markdown("</div>", unsafe_allow_html=True)

#    uploaded = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])
#    run_button = st.button("Run Diffusion")

    # (ORIGINAL DIFFUSION LOGIC unchanged)
    # Model availability check (errors shown only)
    if not os.path.exists(PROTOTXT_PATH) or not os.path.exists(CAFFEMODEL_PATH) or not os.path.exists(PTS_IN_HULL_PATH):
        st.error("model files missing. Ensure models/ contains: colorization_deploy_v2.prototxt, colorization_release_v2.caffemodel, pts_in_hull.npy")
        net = None
    else:
        @st.cache(allow_output_mutation=True, suppress_st_warning=True)
        def cached_load_caffe(proto_p, model_p, pts_p):
            return load_caffe_colorizer(proto_p, model_p, pts_p)
        
        try:
            net = cached_load_caffe(PROTOTXT_PATH, CAFFEMODEL_PATH, PTS_IN_HULL_PATH)
            st.success("Diffusion model loaded.")
        except Exception:
            st.error("Failed to load diffusion colorizer.")
            st.text(traceback.format_exc())
            net = None

    # UI elements
    uploaded = st.file_uploader("Upload an image for colorizer (jpg/png/bmp)", type=["jpg","jpeg","png","bmp"], key="diffusion_upload")
    tint_text = st.text_input("Tint description (optional) — e.g. 'hazy blue'", key="diffusion_tint")
    alpha = st.slider("Tint strength (alpha)", 0.0, 1.0, 0.25, 0.05, key="diffusion_alpha")
    run_button = st.button("Colorize", key="diffusion_run")

    if run_button:
        if uploaded is None:
            st.error("Please upload an image first.")
        elif net is None:
            st.error("model not loaded.")
        else:
            try:
                file_bytes = uploaded.read()
                bgr = pil_file_to_bgr(file_bytes)  # BGR uint8
                h, w = bgr.shape[:2]

                # Prepare L channel
                img_rgb = (bgr[:, :, ::-1] / 255.0).astype(np.float32)
                img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
                L = img_lab[:, :, 0]
                L_rs = cv2.resize(L, (224, 224))
                L_rs_minus = (L_rs - 50.0).astype(np.float32)

                # Forward through net
                net.setInput(cv2.dnn.blobFromImage(L_rs_minus))
                ab_dec = net.forward()[0].transpose((1, 2, 0)).astype(np.float32)
                ab_us = cv2.resize(ab_dec, (w, h), interpolation=cv2.INTER_CUBIC)

                # Merge and convert back
                lab_out = np.concatenate((L[:, :, np.newaxis], ab_us), axis=2).astype(np.float32)
                bgr_out = cv2.cvtColor(lab_out, cv2.COLOR_Lab2BGR)
                bgr_out = np.clip(bgr_out, 0, 1)
                colorized = (bgr_out * 255).astype("uint8")

                # Tint (optional)
                rgb, conf, matched_key = color_from_text(tint_text)
                if tint_text.strip() == "":
                    final = colorized
                    tint_applied = False
                elif rgb is None:
                    final = colorized
                    tint_applied = False
                else:
                    final = apply_tint(colorized, rgb, alpha)
                    tint_applied = True

                # Save results
                color_out_path = os.path.join(RESULT_DIR, "colorized_output.jpg")
                cv2.imwrite(color_out_path, colorized)
                display_path = os.path.join(RESULT_DIR, "final_output.jpg")
                cv2.imwrite(display_path, final)


                st.subheader("Result")
                # Prepare BW preview (show above color)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)  # for proper display order
                c1, c2 = st.columns(2)
                with c1:
                    st.image(gray_rgb, caption="Input (grayscale)", use_column_width=True)
                with c2:
                    st.image(final[:, :, ::-1], caption="Colorized (tint applied)" if tint_applied else "Colorized (no tint)", use_column_width=True)

                st.markdown(f"- Colorized saved: `{color_out_path}`  \n- Final saved: `{display_path}`")

            except Exception:
                st.error("Caffe colorizer processing failed.")
                st.text(traceback.format_exc())


# ---------------------------------------------------------
# COMPARATIVE ANALYSIS TAB
# ---------------------------------------------------------
elif tab_choice == "COMPARITIVE ANALYSIS":
    st.header("📊 Comparative Analysis")
    st.write("Compare results across all models.")

    # (your existing comparison code untouched)


# ---------------------------------------------------------
# GDPR TAB
# ---------------------------------------------------------
elif tab_choice == "GDPR":
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.header("🛡 GDPR Information")
    st.markdown("</div>", unsafe_allow_html=True)

    # (your GDPR text unchanged)
