"""Data loading and coarse semantic category construction for THINGS-EEG2.

Loads:
  - Preprocessed 17-channel 100 Hz float32 EEG from `shakkak13/things-eeg2-preprocessed`
  - Precomputed OpenCLIP ViT-H/14 visual & text embeddings from `LidongYang/EEG_Image_decode`
  - Leak-free coarse semantic superordinate categories (20 canonical THINGS-style groups)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sklearn.cluster import KMeans


COARSE_CATEGORY_NAMES: list[str] = [
    "animal",
    "bird",
    "insect",
    "food",
    "fruit or vegetable",
    "drink",
    "vehicle",
    "clothing or accessory",
    "furniture",
    "electronic device",
    "kitchenware or container",
    "tool or hardware",
    "musical instrument",
    "sports equipment",
    "toy or game",
    "plant or flower",
    "body part",
    "building or structure",
    "weapon",
    "household object",
]


@dataclass
class ThingsEEG2Bundle:
    subject: str
    eeg_train: torch.Tensor              # [N_train, R_train, C, T]
    eeg_test: torch.Tensor               # [200, R_test, C, T]
    img_feat_train: torch.Tensor         # [N_train, 1024] L2-normalized
    txt_feat_train: torch.Tensor         # [N_train, 1024] L2-normalized
    img_feat_test: torch.Tensor          # [200, 1024] L2-normalized
    txt_feat_test: torch.Tensor          # [200, 1024] L2-normalized
    coarse_bank: torch.Tensor            # [K, 1024] L2-normalized
    coarse_names: list[str]
    coarse_id_train: torch.Tensor        # [N_train]
    coarse_id_test: torch.Tensor         # [200]
    train_concepts: list[str]
    test_concepts: list[str]
    test_img_files: list[str]
    ch_names: list[str]
    times: np.ndarray


def _clean_concept_name(raw: str) -> str:
    # e.g. "00001_aircraft_carrier" -> "aircraft carrier"
    parts = str(raw).split("_", 1)
    name = parts[1] if len(parts) == 2 and parts[0].isdigit() else str(raw)
    return name.replace("_", " ").strip()


def _align_feature_count(feat: torch.Tensor, target_n: int) -> torch.Tensor:
    if feat.shape[0] == target_n:
        return feat.float()
    if target_n % feat.shape[0] == 0:
        repeat_k = target_n // feat.shape[0]
        return feat.float().repeat_interleave(repeat_k, dim=0)
    raise ValueError(f"Cannot align feature tensor of shape {tuple(feat.shape)} to target N={target_n}")


def build_or_load_coarse_bank(
    train_txt_features: torch.Tensor,
    cache_dir: Path,
    use_open_clip: bool = True,
) -> tuple[torch.Tensor, list[str]]:
    """Build or load L2-normalized [K, 1024] coarse superordinate text embeddings."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "coarse_categories_vith14.pt"
    if cache_file.exists():
        blob = torch.load(cache_file, map_location="cpu", weights_only=False)
        return F.normalize(blob["embeddings"].float(), dim=-1), list(blob["names"])

    if use_open_clip:
        try:
            import gc
            import open_clip

            model, _, _ = open_clip.create_model_and_transforms("ViT-H-14", pretrained="laion2b_s32b_b79k")
            tokenizer = open_clip.get_tokenizer("ViT-H-14")
            model.eval()
            prompts = [
                f"a photo of an {name}" if name[0].lower() in "aeiou" else f"a photo of a {name}"
                for name in COARSE_CATEGORY_NAMES
            ]
            with torch.no_grad():
                toks = tokenizer(prompts)
                emb = model.encode_text(toks).float()
                emb = F.normalize(emb, dim=-1).cpu()
            torch.save({"embeddings": emb, "names": COARSE_CATEGORY_NAMES}, cache_file)
            del model, tokenizer, toks
            gc.collect()
            return emb, list(COARSE_CATEGORY_NAMES)
        except Exception as exc:
            print(f"[INFO] OpenCLIP ViT-H-14 unavailable ({exc}); falling back to train-only K-Means coarse prototypes.")

    # Leak-free fallback: cluster ONLY training text embeddings into K=20 coarse prototypes
    unique_train = train_txt_features[::10] if train_txt_features.shape[0] == 16540 else train_txt_features
    km = KMeans(n_clusters=len(COARSE_CATEGORY_NAMES), random_state=42, n_init=10)
    km.fit(F.normalize(unique_train.float(), dim=-1).numpy())
    centers = F.normalize(torch.from_numpy(km.cluster_centers_).float(), dim=-1)
    names = [f"semantic_cluster_{i:02d}" for i in range(len(COARSE_CATEGORY_NAMES))]
    return centers, names


def load_things_eeg2(
    subject: str = "sub-08",
    eeg_repo_id: str = "shakkak13/things-eeg2-preprocessed",
    clip_repo_id: str = "LidongYang/EEG_Image_decode",
    cache_dir: str | Path = "data_cache",
    use_open_clip_coarse: bool = True,
) -> ThingsEEG2Bundle:
    """Download (if needed) and load THINGS-EEG2 EEG + OpenCLIP ViT-H/14 embeddings."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    train_eeg_path = hf_hub_download(
        repo_id=eeg_repo_id,
        filename=f"things-eeg2_{subject}_preprocessed_eeg_training.npy",
        repo_type="dataset",
        local_dir=str(cache_path / "hf_eeg"),
    )
    test_eeg_path = hf_hub_download(
        repo_id=eeg_repo_id,
        filename=f"things-eeg2_{subject}_preprocessed_eeg_test.npy",
        repo_type="dataset",
        local_dir=str(cache_path / "hf_eeg"),
    )
    meta_path = hf_hub_download(
        repo_id=eeg_repo_id,
        filename="image_metadata.npy",
        repo_type="dataset",
        local_dir=str(cache_path / "hf_eeg"),
    )

    train_feat_path = hf_hub_download(
        repo_id=clip_repo_id,
        filename="ViT-H-14_features_train.pt",
        repo_type="dataset",
        local_dir=str(cache_path / "hf_clip"),
    )
    test_feat_path = hf_hub_download(
        repo_id=clip_repo_id,
        filename="ViT-H-14_features_test.pt",
        repo_type="dataset",
        local_dir=str(cache_path / "hf_clip"),
    )

    tr_dict = np.load(train_eeg_path, allow_pickle=True).item()
    te_dict = np.load(test_eeg_path, allow_pickle=True).item()
    meta = np.load(meta_path, allow_pickle=True).item()

    eeg_train = torch.from_numpy(np.asarray(tr_dict["preprocessed_eeg_data"], dtype=np.float32))
    eeg_test = torch.from_numpy(np.asarray(te_dict["preprocessed_eeg_data"], dtype=np.float32))
    ch_names = [str(c) for c in tr_dict.get("ch_names", [f"Ch{i}" for i in range(eeg_train.shape[-2])])]
    times = np.asarray(tr_dict.get("times", np.linspace(-0.2, 0.8, eeg_train.shape[-1])), dtype=np.float32)

    tr_feat = torch.load(train_feat_path, map_location="cpu", weights_only=False)
    te_feat = torch.load(test_feat_path, map_location="cpu", weights_only=False)

    n_train = eeg_train.shape[0]
    n_test = eeg_test.shape[0]
    img_feat_train = F.normalize(_align_feature_count(tr_feat["img_features"], n_train), dim=-1)
    txt_feat_train = F.normalize(_align_feature_count(tr_feat["text_features"], n_train), dim=-1)
    img_feat_test = F.normalize(_align_feature_count(te_feat["img_features"], n_test), dim=-1)
    txt_feat_test = F.normalize(_align_feature_count(te_feat["text_features"], n_test), dim=-1)

    coarse_bank, coarse_names = build_or_load_coarse_bank(
        txt_feat_train, cache_dir=cache_path, use_open_clip=use_open_clip_coarse
    )
    # Assign superordinate categories via cross-modal Image-to-Text CLIP similarity
    # (avoids Text-to-Text hubness collapse and matches CLIP's pretraining objective)
    coarse_id_train = (img_feat_train @ coarse_bank.T).argmax(dim=-1)
    coarse_id_test = (img_feat_test @ coarse_bank.T).argmax(dim=-1)

    train_concepts = [_clean_concept_name(c) for c in meta["train_img_concepts"]]
    test_concepts = [_clean_concept_name(c) for c in meta["test_img_concepts"]]
    test_img_files = [str(f) for f in meta["test_img_files"]]

    return ThingsEEG2Bundle(
        subject=subject,
        eeg_train=eeg_train,
        eeg_test=eeg_test,
        img_feat_train=img_feat_train,
        txt_feat_train=txt_feat_train,
        img_feat_test=img_feat_test,
        txt_feat_test=txt_feat_test,
        coarse_bank=coarse_bank,
        coarse_names=coarse_names,
        coarse_id_train=coarse_id_train,
        coarse_id_test=coarse_id_test,
        train_concepts=train_concepts,
        test_concepts=test_concepts,
        test_img_files=test_img_files,
        ch_names=ch_names,
        times=times,
    )


def sample_conflicting_coarse_ids(
    true_coarse_ids: torch.Tensor,
    num_coarse: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Deterministically generate wrong/conflicting coarse category IDs != true_coarse_ids."""
    offsets = torch.randint(1, num_coarse, true_coarse_ids.shape, generator=generator, device="cpu")
    return (true_coarse_ids.cpu() + offsets) % num_coarse
