import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

import re

DINO_ID = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
SLM_ID = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
BATCH_SIZE = 4
ACCUM_STEPS = 8
EPOCHS = 3
LEARNING_RATE = 1e-5
MAX_CAPTION_TOKENS = 112


class OnTheFlyQuadrantTransform:
    def __init__(self, processor):
        self.processor = processor

    @staticmethod
    def _crops(pil_img: Image.Image):
        img_448 = pil_img.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC)
        return [
            img_448.resize((224, 224), Image.Resampling.BICUBIC),
            img_448.crop((0, 0, 224, 224)),
            img_448.crop((224, 0, 448, 224)),
            img_448.crop((0, 224, 224, 448)),
            img_448.crop((224, 224, 448, 448)),
        ]

    def batch(self, images):
        crops = [crop for image in images for crop in self._crops(image)]
        pixel_values = self.processor(images=crops, return_tensors="pt")["pixel_values"]
        return pixel_values.view(len(images), 5, *pixel_values.shape[1:])


class SmolGlasses(nn.Module):
    def __init__(self, slm_dim: int = 2048):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(DINO_ID, torch_dtype=torch.float16).eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

        self.num_reg = self.encoder.config.num_register_tokens
        v_dim = self.encoder.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(v_dim * 4, slm_dim),
            nn.GELU(),
            nn.Linear(slm_dim, slm_dim),
        ).to(torch.bfloat16)
        self.view_sep = nn.Parameter(torch.randn(1, 1, slm_dim, dtype=torch.bfloat16) * 0.02)

    @staticmethod
    def _pixel_shuffle_2x(grid: torch.Tensor) -> torch.Tensor:
        batch, height, width, dim = grid.shape
        grid = grid.view(batch, height // 2, 2, width // 2, 2, dim)
        grid = grid.permute(0, 1, 3, 2, 4, 5).contiguous()
        return grid.view(batch, (height // 2) * (width // 2), dim * 4)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch = pixel_values.size(0)
        flat_crops = pixel_values.view(batch * 5, 3, 224, 224).to(dtype=torch.float16)

        with torch.no_grad():
            output = self.encoder(pixel_values=flat_crops).last_hidden_state
            patches = output[:, 1 + self.num_reg :, :].view(batch, 5, 14, 14, 384)

        global_grid = patches[:, 0]
        top = torch.cat([patches[:, 1], patches[:, 2]], dim=2)
        bottom = torch.cat([patches[:, 3], patches[:, 4]], dim=2)
        full_grid = torch.cat([top, bottom], dim=1)
        global_tokens = self.projector(self._pixel_shuffle_2x(global_grid).to(torch.bfloat16))
        detailed_tokens = self.projector(self._pixel_shuffle_2x(full_grid).to(torch.bfloat16))
        separator = self.view_sep.expand(batch, -1, -1)
        return torch.cat([global_tokens, separator, detailed_tokens], dim=1)


def _choose_flickr_caption(example):
    return {"image": example["image"], "caption": random.choice(example["caption"])}


def _choose_textcaps_caption(example):
    return {"image": example["image"], "caption": random.choice(example["caption_str"])}

def _extract_memecap_caption(example):
    assistant_messages = [
        message["content"]
        for message in example["messages"]
        if message.get("role") == "assistant" and message.get("content")
    ]
    text = assistant_messages[-1].strip()
    text = re.sub(
        r"^(the )?meme poster is trying to (convey|say|express|show)\s+(that\s+)?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return {"image": example["images"][0], "caption": text[0].upper() + text[1:]}

def load_training_datasets():
    flickr = load_dataset(
        "lmms-lab-encoder/flickr30k", split="test"
    )
    textcaps = load_dataset(
        "lmms-lab-encoder/TextCaps", split="train"
    )
    memecap = load_dataset(
        "Leonardo6/memecap", split="train"
    )

    sources = [
        (flickr, 12000, _choose_flickr_caption),
        (textcaps, 8000, _choose_textcaps_caption),
        (memecap, 6384, _extract_memecap_caption),
    ]
    return ConcatDataset(
        [
            CaptionDataset(dataset.select(range(min(limit, len(dataset)))), caption_fn)
            for dataset, limit, caption_fn in sources
        ]
    )


class CaptionDataset(Dataset):
    def __init__(self, dataset, caption_fn):
        self.dataset = dataset
        self.caption_fn = caption_fn

    def __getitem__(self, index):
        example = self.caption_fn(self.dataset[index])
        return example["image"], example["caption"]

    def __len__(self):
        return len(self.dataset)

def save_checkpoint(path, glasses):
    torch.save(
        {
            "projector": glasses.projector.state_dict(),
            "view_sep": glasses.view_sep.detach().cpu(),
        },
        path,
    )

class CaptionCollator:
    def __init__(self, tokenizer, transform, max_length=112):
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length

    def __call__(self, batch):
        images, captions = zip(*batch)
        pixel_values = self.transform.batch(images)
        caption_encodings = self.tokenizer(
            [caption + self.tokenizer.eos_token for caption in captions],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            add_special_tokens=False,
        )
        return pixel_values, caption_encodings.input_ids, caption_encodings.attention_mask


def configure_dataloader_worker(_worker_id):
    torch.set_num_threads(1)
    random.seed((torch.initial_seed() + _worker_id) % (2**32))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Fine-tuning requires a CUDA GPU for the notebook's 4-bit SLM setup.")

    model_dir = Path(__file__).resolve().parent
    checkpoint_path = model_dir / "glasses_stage1_final.pt"
    output_path = model_dir / "glasses_multidataset_finetuned.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Existing checkpoint not found: {checkpoint_path}")

    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(SLM_ID)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    slm = AutoModelForCausalLM.from_pretrained(
        SLM_ID, quantization_config=quantization_config, device_map="auto"
    ).eval()
    for parameter in slm.parameters():
        parameter.requires_grad = False

    processor = AutoImageProcessor.from_pretrained(DINO_ID)
    transform = OnTheFlyQuadrantTransform(processor)
    glasses = SmolGlasses(slm_dim=slm.config.hidden_size).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    glasses.projector.load_state_dict(checkpoint["projector"])
    with torch.no_grad():
        glasses.view_sep.copy_(
            checkpoint["view_sep"].to(device=device, dtype=glasses.view_sep.dtype)
        )

    train_dataset = load_training_datasets()
    total_batches = math.ceil(len(train_dataset) / BATCH_SIZE)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2,
    worker_init_fn=configure_dataloader_worker,
    collate_fn=CaptionCollator(tokenizer, transform, max_length=MAX_CAPTION_TOKENS),
    )

    glasses.train()
    glasses.encoder.eval()
    trainable_parameters = [parameter for parameter in glasses.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters, lr=LEARNING_RATE, weight_decay=0.01
    )
    opt_steps_per_epoch = math.ceil(total_batches / ACCUM_STEPS)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=opt_steps_per_epoch * EPOCHS, eta_min=1e-5
    )

    prefix_ids = tokenizer(
        "<|im_start|>user\n", return_tensors="pt", add_special_tokens=False
    ).input_ids[0].to(device)
    middle_ids = tokenizer(
        "\nDescribe this image literally.<|im_end|>\n<|im_start|>assistant\n",
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids[0].to(device)
    embed_layer = slm.get_input_embeddings()

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        progress = tqdm(loader, total=total_batches, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for step, (pixel_values, caption_ids, caption_mask) in enumerate(progress):
            batch_size = pixel_values.size(0)
            pixel_values = pixel_values.to(device)
            caption_ids = caption_ids.to(device)
            caption_mask = caption_mask.to(device)

            visual_embeds = glasses(pixel_values).to(torch.bfloat16)
            prefix_embeds = (
                embed_layer(prefix_ids).unsqueeze(0).expand(batch_size, -1, -1).to(torch.bfloat16)
            )
            middle_embeds = (
                embed_layer(middle_ids).unsqueeze(0).expand(batch_size, -1, -1).to(torch.bfloat16)
            )
            caption_embeds = embed_layer(caption_ids).to(torch.bfloat16)
            inputs_embeds = torch.cat(
                [prefix_embeds, visual_embeds, middle_embeds, caption_embeds], dim=1
            )

            ignored_length = prefix_embeds.size(1) + visual_embeds.size(1) + middle_embeds.size(1)
            labels = torch.cat(
                [
                    torch.full(
                        (batch_size, ignored_length), -100, dtype=torch.long, device=device
                    ),
                    caption_ids.masked_fill(caption_mask == 0, -100),
                ],
                dim=1,
            )
            attention_mask = torch.cat(
                [
                    torch.ones(
                        (batch_size, ignored_length), dtype=torch.long, device=device
                    ),
                    caption_mask,
                ],
                dim=1,
            )
            outputs = slm(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
            shifted_logits = outputs.logits[:, :-1, :].float()
            shifted_labels = labels[:, 1:]
            valid = shifted_labels.ne(-100)
            safe_labels = shifted_labels.masked_fill(~valid, 0)
            log_probs = F.log_softmax(shifted_logits, dim=-1)
            log_pt = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
            focal_weights = (1.0 - log_pt.exp()).pow(0)
            loss = (-(focal_weights * log_pt) * valid).sum() / valid.sum().clamp_min(1)
            accumulation_window = min(
                ACCUM_STEPS,
                total_batches - (step // ACCUM_STEPS) * ACCUM_STEPS,
            )
            (loss / accumulation_window).backward()

            if (step + 1) % ACCUM_STEPS == 0 or step + 1 == total_batches:
                torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                if (step + 1) % (250 * ACCUM_STEPS) == 0:
                    save_checkpoint(
                        model_dir / f"glasses_multidataset_step_{(step + 1) // ACCUM_STEPS}.pt",
                        glasses,
                    )

            progress.set_postfix(loss=f"{loss.item():.4f}")

    save_checkpoint(output_path, glasses)
    print(f"Fine-tuned checkpoint saved to {output_path}")


if __name__ == "__main__":
    import os, warnings
    os.environ["TORCH_LOGS"] = "-all"
    warnings.filterwarnings("ignore", message=".*register_constant\\(\\) on Enum subclasses is deprecated.*")

    main()
