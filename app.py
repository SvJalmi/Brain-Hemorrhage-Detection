

from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import nibabel as nib
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

C2_CHECKPOINT = (
    ROOT / "models" / "classification"
    / "best_efficientnet_b0_c2_full_finetune_tbihemoct.pth"
)

V2_CHECKPOINT = (
    ROOT / "models" / "segmentation"
    / "small_unet_mbh_seg25_v2_resumed_best.pt"
)

DEVICE = torch.device("cpu")

CLASSIFICATION_NAMES = [
    "Epidural (EDH)",
    "Subdural (SDH)",
    "Subarachnoid (SAH)",
    "Intraparenchymal (IPH)",
    "Intraventricular (IVH)",
]

SEGMENTATION_NAMES = [
    "Background",
    "Epidural (EDH)",
    "Intraparenchymal (IPH)",
    "Intraventricular (IVH)",
    "Subarachnoid (SAH)",
    "Subdural (SDH)",
]

# Class 0 = black background.
# Classes 1-5 = unchanged hemorrhage colours.
SEGMENTATION_COLORS = [
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (1.0, 0.5, 0.0),
    (0.0, 0.3, 1.0),
    (0.0, 0.8, 0.2),
    (0.7, 0.0, 0.8),
]

CLASSIFICATION_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.485, 0.485],
        std=[0.229, 0.229, 0.229],
    ),
])

IMAGE_SIZE = 256
NUM_SEGMENTATION_CLASSES = 6


# ============================================================
# SEGMENTATION MODEL
# Same architecture as trained V2 model
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = DoubleConv(1, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)

        self.bottleneck = DoubleConv(64, 96)
        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(
            96, 64, 2, stride=2
        )
        self.dec3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(
            64, 32, 2, stride=2
        )
        self.dec2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(
            32, 16, 2, stride=2
        )
        self.dec1 = DoubleConv(32, 16)

        self.final = nn.Conv2d(16, 6, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(
            torch.cat([self.up3(b), e3], dim=1)
        )

        d2 = self.dec2(
            torch.cat([self.up2(d3), e2], dim=1)
        )

        d1 = self.dec1(
            torch.cat([self.up1(d2), e1], dim=1)
        )

        return self.final(d1)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_classification_model():

    if not C2_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"C2 checkpoint not found: {C2_CHECKPOINT}"
        )

    model = efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASSIFICATION_NAMES),
    )

    checkpoint = torch.load(
        C2_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model


@st.cache_resource
def load_segmentation_model():

    if not V2_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"V2 checkpoint not found: {V2_CHECKPOINT}"
        )

    model = SmallUNet()

    checkpoint = torch.load(
        V2_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, checkpoint


# ============================================================
# CLASSIFICATION INFERENCE
# ============================================================

def classify_ct_image(model, image):

    image = image.convert("L").convert("RGB")

    tensor = CLASSIFICATION_TRANSFORM(
        image
    ).unsqueeze(0)

    with torch.inference_mode():

        logits = model(tensor.to(DEVICE))

        probabilities = torch.sigmoid(
            logits
        )[0].cpu().numpy()

    return probabilities


# ============================================================
# SEGMENTATION PREPROCESSING
# Matches V2 training and evaluation
# ============================================================

def preprocess_segmentation_slice(image_slice):

    image = image_slice.astype(np.float32)

    low, high = np.percentile(
        image, [1, 99]
    )

    if high > low:

        image = (
            np.clip(image, low, high) - low
        ) / (high - low)

    else:

        image = np.zeros_like(
            image,
            dtype=np.float32,
        )

    tensor = torch.from_numpy(
        image.copy()
    ).float()[None, None]

    tensor = F.interpolate(
        tensor,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )

    return tensor


# ============================================================
# 3D SEGMENTATION INFERENCE
# ============================================================

def segment_ct_volume(
    model,
    volume,
    progress_bar,
):

    original_shape = volume.shape

    if volume.ndim != 3:
        raise ValueError(
            "The uploaded NIfTI image must be a 3D volume."
        )

    predictions = np.zeros(
        original_shape,
        dtype=np.uint8,
    )

    with torch.inference_mode():

        for z in range(original_shape[2]):

            image_tensor = preprocess_segmentation_slice(
                volume[:, :, z]
            )

            logits = model(
                image_tensor.to(DEVICE)
            )

            prediction = logits.argmax(dim=1)[0]

            prediction = F.interpolate(
                prediction[None, None].float(),
                size=original_shape[:2],
                mode="nearest",
            )[0, 0]

            predictions[:, :, z] = (
                prediction.cpu()
                .numpy()
                .astype(np.uint8)
            )

            progress_bar.progress(
                (z + 1) / original_shape[2],
                text=(
                    f"Processing slice "
                    f"{z + 1}/{original_shape[2]}"
                ),
            )

    return predictions


# ============================================================
# VISUALIZATION
# ============================================================

def create_segmentation_overlay(
    image_slice,
    mask_slice,
):

    image = image_slice.astype(np.float32)

    low, high = np.percentile(
        image, [1, 99]
    )

    if high > low:

        image = (
            np.clip(image, low, high) - low
        ) / (high - low)

    else:

        image = np.zeros_like(image)

    rgb = np.repeat(
        image[:, :, None],
        3,
        axis=2,
    )

    color_mask = np.zeros_like(rgb)

    for class_id in range(1, 6):

        color_mask[
            mask_slice == class_id
        ] = SEGMENTATION_COLORS[class_id]

    overlay = rgb.copy()

    foreground = mask_slice > 0

    overlay[foreground] = (
        0.55 * rgb[foreground]
        + 0.45 * color_mask[foreground]
    )

    return rgb, overlay


def calculate_predicted_volumes(
    mask,
    voxel_spacing,
):

    voxel_volume_mm3 = float(
        np.prod(voxel_spacing)
    )

    rows = []

    for class_id in range(1, 6):

        voxel_count = int(
            np.sum(mask == class_id)
        )

        volume_ml = (
            voxel_count
            * voxel_volume_mm3
            / 1000.0
        )

        rows.append({
            "Subtype": SEGMENTATION_NAMES[class_id],
            "Predicted Voxels": voxel_count,
            "Predicted Volume (mL)": round(
                volume_ml, 3
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# STREAMLIT INTERFACE
# ============================================================

st.set_page_config(
    page_title="ICH Detection and Segmentation",
    page_icon="🧠",
    layout="wide",
)

st.title("Intracranial Hemorrhage Analysis")

st.markdown(
    "**Multi-Stage Deep Learning Framework for "
    "ICH Detection, Subtype Classification, "
    "and 3D Segmentation from Non-Contrast CT**"
)

st.caption(
    "Research prototype | EfficientNet-B0 C2 + "
    "Small U-Net V2 | CPU inference"
)

st.warning(
    "Research demonstration only. This application is not a "
    "clinical diagnostic tool. The classification and segmentation "
    "models were trained on different datasets and are demonstrated "
    "as separate experimental modules. Predictions require "
    "independent clinical validation."
)

tab1, tab2, tab3 = st.tabs([
    "2D ICH Classification",
    "3D ICH Segmentation",
    "Model Information",
])


# ============================================================
# TAB 1: CLASSIFICATION
# ============================================================

with tab1:

    st.header(
        "EfficientNet-B0 — Subtype Classification"
    )

    st.write(
        "Upload a 2D non-contrast CT image in PNG or JPG format."
    )

    classification_file = st.file_uploader(
        "Upload CT image",
        type=["png", "jpg", "jpeg"],
        key="classification_upload",
    )

    if classification_file is not None:

        image = Image.open(
            classification_file
        ).convert("L")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Input CT Image")

            st.image(
                image,
                caption="Uploaded CT image",
                width="stretch",
            )

        with col2:

            st.subheader("Classification Results")

            if st.button(
                "Run ICH Classification",
                type="primary",
                key="run_classification",
            ):

                try:

                    with st.spinner(
                        "Running EfficientNet-B0 inference..."
                    ):

                        model = load_classification_model()

                        probabilities = classify_ct_image(
                            model,
                            image,
                        )

                    results = pd.DataFrame({
                        "Hemorrhage Subtype": CLASSIFICATION_NAMES,
                        "Probability": probabilities,
                    })

                    results["Probability (%)"] = (
                        results["Probability"] * 100
                    ).round(2)

                    results = results.sort_values(
                        "Probability",
                        ascending=False,
                    )

                    st.success(
                        "Classification inference completed."
                    )

                    for _, row in results.iterrows():

                        st.write(
                            f"**{row['Hemorrhage Subtype']} — "
                            f"{row['Probability (%)']:.2f}%**"
                        )

                        st.progress(
                            float(row["Probability"])
                        )

                    detected = [
                        CLASSIFICATION_NAMES[i]
                        for i, value in enumerate(probabilities)
                        if value >= 0.5
                    ]

                    st.subheader(
                        "Threshold-Based Predictions"
                    )

                    if detected:

                        for name in detected:
                            st.write(f"- {name}")

                    else:

                        st.write(
                            "No subtype probability reached "
                            "the 0.5 threshold."
                        )

                    st.caption(
                        "Five independent sigmoid probabilities are used. "
                        "They do not need to sum to 100%."
                    )

                except Exception as error:

                    st.error(
                        f"Classification error: {error}"
                    )


# ============================================================
# TAB 2: 3D SEGMENTATION
# ============================================================

with tab2:

    st.header(
        "Small U-Net V2 — 3D CT Segmentation"
    )

    st.write(
        "Upload a 3D NIfTI CT volume (.nii or .nii.gz). "
        "The model processes the volume slice by slice."
    )

    segmentation_file = st.file_uploader(
        "Upload 3D NIfTI volume",
        type=["nii", "gz"],
        key="segmentation_upload",
    )

    if segmentation_file is not None:

        if not (
            segmentation_file.name.endswith(".nii")
            or segmentation_file.name.endswith(".nii.gz")
        ):

            st.error(
                "Please upload a .nii or .nii.gz file."
            )

        else:

            st.write(
                f"Uploaded file: **{segmentation_file.name}**"
            )

            if st.button(
                "Run 3D Segmentation",
                type="primary",
                key="run_segmentation",
            ):

                temporary_path = None

                try:

                    suffix = (
                        ".nii.gz"
                        if segmentation_file.name.endswith(".nii.gz")
                        else ".nii"
                    )

                    with tempfile.NamedTemporaryFile(
                        suffix=suffix,
                        delete=False,
                    ) as temporary_file:

                        temporary_file.write(
                            segmentation_file.getvalue()
                        )

                        temporary_path = temporary_file.name

                    nii = nib.load(temporary_path)

                    volume = nii.get_fdata(
                        dtype=np.float32
                    )

                    if volume.ndim != 3:

                        raise ValueError(
                            f"Expected a 3D volume, "
                            f"got shape {volume.shape}"
                        )

                    st.write(
                        "**Original volume dimensions:**",
                        volume.shape,
                    )

                    st.write(
                        "**Voxel spacing (mm):**",
                        nii.header.get_zooms()[:3],
                    )

                    model, checkpoint = (
                        load_segmentation_model()
                    )

                    st.info(
                        f"Loaded V2 checkpoint — epoch "
                        f"{checkpoint.get('epoch', 'unknown')}"
                    )

                    progress_bar = st.progress(
                        0,
                        text="Starting segmentation...",
                    )

                    predictions = segment_ct_volume(
                        model,
                        volume,
                        progress_bar,
                    )

                    progress_bar.empty()

                    st.success(
                        "3D segmentation inference completed."
                    )

                    # Preserve original NIfTI geometry.
                    output_image = nib.Nifti1Image(
                        predictions,
                        nii.affine,
                        header=nii.header.copy(),
                    )

                    output_image.set_data_dtype(
                        np.uint8
                    )

                    output_image.header.set_data_dtype(
                        np.uint8
                    )

                    with tempfile.NamedTemporaryFile(
                        suffix=".nii.gz",
                        delete=False,
                    ) as output_temp:

                        output_path = output_temp.name

                    try:

                        nib.save(
                            output_image,
                            output_path,
                        )

                        with open(
                            output_path, "rb"
                        ) as file:

                            nifti_bytes = file.read()

                    finally:

                        Path(output_path).unlink(
                            missing_ok=True
                        )

                    st.download_button(
                        "Download 3D Segmentation Mask (.nii.gz)",
                        data=nifti_bytes,
                        file_name="ICH_segmentation_mask.nii.gz",
                        mime="application/gzip",
                    )

                    # ============================================
                    # PREDICTED VOLUME CALCULATIONS
                    # Original calculation retained.
                    # ============================================

                    voxel_spacing = (
                        nii.header.get_zooms()[:3]
                    )

                    volume_table = (
                        calculate_predicted_volumes(
                            predictions,
                            voxel_spacing,
                        )
                    )

                    st.subheader(
                        "Subtype-wise Predicted Volumes"
                    )

                    st.dataframe(
                        volume_table,
                        width="stretch",
                        hide_index=True,
                    )

                    csv_bytes = volume_table.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Volume Summary (CSV)",
                        data=csv_bytes,
                        file_name="ICH_predicted_volume_summary.csv",
                        mime="text/csv",
                    )

                    # ============================================
                    # PRESENTATION-READY VISUALIZATION
                    # ============================================

                    st.subheader(
                        "Segmentation Visualization"
                    )

                    slice_index = st.slider(
                        "Select axial slice",
                        min_value=0,
                        max_value=volume.shape[2] - 1,
                        value=volume.shape[2] // 2,
                    )

                    original_slice = volume[:, :, slice_index]

                    predicted_slice = (
                        predictions[:, :, slice_index]
                    )

                    original_display, overlay = (
                        create_segmentation_overlay(
                            original_slice,
                            predicted_slice,
                        )
                    )

                    # IMPORTANT:
                    # Transpose only spatial dimensions.
                    # Preserve RGB channel dimension.

                    original_display = np.transpose(
                        original_display,
                        (1, 0, 2),
                    )

                    predicted_display = (
                        predicted_slice.T
                    )

                    overlay_display = np.transpose(
                        overlay,
                        (1, 0, 2),
                    )

                    # Background class 0 = black.
                    segmentation_cmap = ListedColormap(
                        SEGMENTATION_COLORS
                    )

                    fig, axes = plt.subplots(
                        1,
                        3,
                        figsize=(18, 7),
                    )

                    # Original CT
                    axes[0].imshow(
                        original_display,
                        cmap="gray",
                        origin="lower",
                    )

                    axes[0].set_title(
                        "Original CT",
                        fontsize=13,
                        fontweight="bold",
                    )

                    # Predicted segmentation
                    axes[1].imshow(
                        predicted_display,
                        cmap=segmentation_cmap,
                        vmin=0,
                        vmax=5,
                        origin="lower",
                        interpolation="nearest",
                    )

                    axes[1].set_title(
                        "Predicted Segmentation",
                        fontsize=13,
                        fontweight="bold",
                    )

                    # CT + segmentation overlay
                    axes[2].imshow(
                        overlay_display,
                        origin="lower",
                    )

                    axes[2].set_title(
                        "CT + Segmentation Overlay",
                        fontsize=13,
                        fontweight="bold",
                    )

                    for axis in axes:
                        axis.axis("off")

                    # Five-subtype colour legend.
                    legend_handles = [
                        Patch(
                            facecolor=SEGMENTATION_COLORS[class_id],
                            edgecolor="black",
                            label=SEGMENTATION_NAMES[class_id],
                        )
                        for class_id in range(1, 6)
                    ]

                    fig.legend(
                        handles=legend_handles,
                        loc="lower center",
                        ncol=5,
                        bbox_to_anchor=(0.5, 0.02),
                        fontsize=10,
                        frameon=True,
                    )

                    plt.tight_layout(
                        rect=[0, 0.12, 1, 1]
                    )

                    st.pyplot(
                        fig,
                        width="stretch",
                    )

                    plt.close(fig)

                    # ============================================
                    # PREDICTED SUBTYPE DISTRIBUTION
                    # ============================================

                    st.subheader(
                        "Predicted Subtype Distribution"
                    )

                    fig2, ax = plt.subplots(
                        figsize=(9, 4)
                    )

                    ax.bar(
                        volume_table["Subtype"],
                        volume_table["Predicted Volume (mL)"],
                    )

                    ax.set_ylabel(
                        "Predicted Volume (mL)"
                    )

                    ax.set_xlabel(
                        "Hemorrhage Subtype"
                    )

                    ax.tick_params(
                        axis="x",
                        rotation=25,
                    )

                    plt.tight_layout()

                    st.pyplot(fig2)

                    plt.close(fig2)

                    st.caption(
                        "Volumes are calculated from predicted voxel "
                        "counts and the NIfTI voxel spacing. They are "
                        "model predictions, not reference lesion volumes."
                    )

                except Exception as error:

                    st.error(
                        f"Segmentation error: {error}"
                    )

                finally:

                    if temporary_path is not None:

                        Path(temporary_path).unlink(
                            missing_ok=True
                        )


# ============================================================
# TAB 3: MODEL INFORMATION
# ============================================================

with tab3:

    st.header(
        "Model Architecture and Configuration"
    )

    st.subheader(
        "Stage 1 — Classification"
    )

    st.write("""
    - Architecture: EfficientNet-B0
    - Training strategy: Full fine-tuning (C2)
    - Output: Five independent sigmoid probabilities
    - Input size: 224 × 224 RGB
    - Threshold: 0.5
    - Dataset: TBI-HemoCT
    """)

    st.subheader(
        "Stage 2 — 3D Segmentation"
    )

    st.write("""
    - Architecture: 2D Small U-Net V2
    - Input: Single-channel CT slices
    - Input size: 256 × 256
    - Encoder channels: 16, 32, 64
    - Bottleneck channels: 96
    - Output classes: Background, EDH, IPH, IVH, SAH, SDH
    - Dataset: MBH-Seg25
    - Processing: Slice-wise inference with 3D mask reconstruction
    """)

    st.subheader(
        "Experimental Limitations"
    )

    st.write("""
    - Classification and segmentation use separate datasets.
    - The segmentation model has limited subtype-wise test performance.
    - Small hemorrhages and certain subtypes may be missed or incorrectly segmented.
    - The displayed segmentation volumes are estimates from model predictions.
    - The application is intended for academic demonstration and research evaluation,
      not clinical diagnosis.
    """)

    st.subheader(
        "Verified Held-Out Test Performance"
    )

    st.write(
        "**C2 Classification:**"
    )

    st.write("""
    - Macro-F1: 0.7208
    - Macro-AUROC: 0.9214
    - Macro-AUPRC: 0.8058
    """)

    st.write(
        "**V2 Segmentation — pooled voxel-level Dice:**"
    )

    st.dataframe(
        pd.DataFrame({
            "Subtype": [
                "EDH",
                "IPH",
                "IVH",
                "SAH",
                "SDH",
            ],
            "Test Dice": [
                0.0000,
                0.4401,
                0.3481,
                0.0819,
                0.1609,
            ],
        }),
        hide_index=True,
        width="stretch",
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Final Year Major Project | Intracranial Hemorrhage "
    "Detection, Classification and 3D Segmentation"
)
