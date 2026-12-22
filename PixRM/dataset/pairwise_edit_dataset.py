"""Dataset for PixRM preference pairs.

Each JSON row describes source image, two edited candidates, an instruction, and
the preferred side (candidate A / ``path1`` is the chosen edit, candidate B /
``path2`` the rejected one).  The dataset itself returns pair metadata; the
collator (:class:`PixRM.dataset.data_collator_qwen3_edit.QWen3_VLDataCollator`)
turns the two sides into *separate pointwise prompts*, so candidate A and B
never share a sequence.  Pairwise supervision is applied later, on the two
independent [mu, log_sigma] reward vectors.
"""

import json
import os
import random

import torch
from torch.utils.data import Dataset
from tqdm import tqdm

__all__ = ["PairwiseEditOriginalDataset"]


class PairwiseEditOriginalDataset(Dataset):
    """Load preference-pair records from one or more JSON files.

    Parameters
    ----------
    json_list : list[str]
        Paths to ``train.json`` / ``valid.json``-style files (a JSON list of
        records).  Relative image paths are resolved from the working directory.
    soft_label : bool
        If True and a record has ``choice_dist``, use the largest normalised
        preference probability as a scalar label.  The Pure-LoRA recipe uses
        hard preference pairs (``soft_label=False``).
    confidence_threshold : float or None
        Optional pre-filter on the record's ``confidence`` field.  Ties are
        already isolated by ``scripts/prepare_pairs.py``; this filter is kept
        for ablations and is disabled in the released config.

    Records whose images are missing or malformed are skipped at access time
    (with a warning) rather than failing the whole epoch.
    """
    def __init__(
        self,
        json_list,
        soft_label=False,
        confidence_threshold=None,
    ):
        self.samples = []
        for json_file in json_list:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.samples.extend(data)

        self.soft_label = soft_label
        self.confidence_threshold = confidence_threshold

        if confidence_threshold is not None:
            new_samples = []
            for sample in tqdm(
                self.samples, desc="Filtering samples according to confidence threshold"
            ):
                if sample.get("confidence", float("inf")) >= confidence_threshold:
                    new_samples.append(sample)
            self.samples = new_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """Return one valid record, skipping malformed/missing-image entries.

        The while-loop retries a random index after an exception.  This mirrors
        the original training behaviour and keeps a bad sample from aborting a
        multi-GPU run; ``prepare_pairs.py`` already validates image identity and
        existence, so the retry path is only a safety net.
        """
        while True:
            try:
                item = self.get_single_item(idx)
                if item is None:
                    # Skip invalid sample by advancing circularly to the next index.
                    return self.__getitem__((idx + 1) % len(self.samples))
                return item
            except Exception as e:
                print(f"Error processing sample at index {idx}: {e}")
                import traceback
                traceback.print_exc()
                index = random.randint(0, len(self.samples) - 1)
                if index == idx:
                    continue
                idx = index

    def get_single_item(self, idx):
        """Build the dict consumed by the collator for one preference pair.

        ``path1`` is the preferred candidate (A) and ``path2`` the rejected one
        (B).  The returned paths and scalars are metadata only; no pairwise tensor
        is handed to the backbone.
        """
        try:
            sample = self.samples[idx]

            # Load image paths
            image_src = sample.get("path_src")
            image_1 = sample.get("path1")
            image_2 = sample.get("path2")

            if not (image_src and image_1 and image_2):
                return None
            if not (os.path.exists(image_src) and os.path.exists(image_1) and os.path.exists(image_2)):
                return None

            text_1 = sample.get("prompt", "")
            text_2 = sample.get("prompt", "")

            # Adaptively extract per-dimension scores when available.
            A_scores, B_scores = None, None
            A_scores_overall, B_scores_overall = None, None

            for k, v in sample.items():
                if k.startswith("model1_dim") and k.endswith("_score") and v is not None:
                    A_scores = v
                elif k.startswith("model2_dim") and k.endswith("_score") and v is not None:
                    B_scores = v

            for k, v in sample.items():
                if k.startswith("model1_overall") and k.endswith("_score") and v is not None:
                    A_scores_overall = v
                elif k.startswith("model2_overall") and k.endswith("_score") and v is not None:
                    B_scores_overall = v

            # Hard preference label: A is preferred by construction.  The
            # collator/backbone do not use this scalar label; pairwise loss is
            # computed from the two pointwise rewards.
            if self.soft_label:
                choice_dist = sample.get("choice_dist", None)
                if not choice_dist or sum(choice_dist) <= 0:
                    return None
                choice_dist = sorted(choice_dist, reverse=True)
                label = torch.tensor(choice_dist[0]) / torch.sum(torch.tensor(choice_dist))
            else:
                label = torch.tensor(1).float()

            return {
                "image_src": image_src,
                "image_1": image_1,
                "image_2": image_2,
                "text_1": text_1,
                "text_2": text_2,
                "label": label,
                "confidence": sample.get("confidence", 1.0),
                "A_scores": A_scores,
                "B_scores": B_scores,
                "A_scores_overall": A_scores_overall,
                "B_scores_overall": B_scores_overall,
            }
        except Exception as e:
            # Log warning to aid data debugging.
            print(f"[WARN] Skipping idx={idx}, reason: {e}")
            return None
