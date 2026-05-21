import json
import os
import re
from pathlib import Path

import accelerate
import pandas
import torch
from accelerate.utils import DataLoaderConfiguration

from diffsynth.diffusion import ModelLogger, launch_training_task
from train import WanTrainingModule, wan_parser


class StereoLatentCacheDataset(torch.utils.data.Dataset):
    CACHE_PATH_KEYS = ("cache_path", "cache_file", "pth_path", "file_path", "path")
    VIDEO_ID_KEYS = ("video_id", "clip_id", "id", "uid")

    def __init__(
        self,
        base_path,
        metadata_path=None,
        repeat=1,
        input_latents_key="input_latents",
        left_latents_key="left_input_latents",
        right_latents_key="right_input_latents",
        context_key="context",
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        expected_num_frames=None,
        crop_num_frames=None,
        max_data_items=None,
    ):
        self.base_path = os.path.abspath(base_path)
        self.metadata_path = metadata_path
        self.repeat = repeat
        self.input_latents_key = input_latents_key
        self.left_latents_key = left_latents_key
        self.right_latents_key = right_latents_key
        self.context_key = context_key
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.expected_num_frames = expected_num_frames
        self.crop_num_frames = crop_num_frames
        self.expected_latent_length = None if expected_num_frames is None else (expected_num_frames - 1) // 4 + 1
        self.crop_latent_length = None if crop_num_frames is None else (crop_num_frames - 1) // 4 + 1
        self.max_data_items = max_data_items
        self.load_from_cache = True
        self.cache_files = self._load_index()
        if len(self.cache_files) == 0:
            raise ValueError(f"No cache samples found under base_path={self.base_path!r} metadata_path={self.metadata_path!r}")

    def _load_index(self):
        if self.metadata_path is None:
            return self._search_cache_files(self.base_path)

        metadata_path = os.path.abspath(self.metadata_path)
        if metadata_path.endswith(".json"):
            with open(metadata_path, "r", encoding="utf-8") as f:
                rows = json.load(f)
        elif metadata_path.endswith(".jsonl"):
            rows = []
            with open(metadata_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        else:
            frame = pandas.read_csv(metadata_path)
            rows = [frame.iloc[i].to_dict() for i in range(len(frame))]

        resolved = []
        for row in rows:
            resolved.append(self._resolve_row_to_cache_path(row))
        return resolved

    def _search_cache_files(self, base_path):
        return sorted(str(path) for path in Path(base_path).rglob("*.pth"))

    def _resolve_row_to_cache_path(self, row):
        for key in self.CACHE_PATH_KEYS:
            value = row.get(key)
            if isinstance(value, str) and value:
                return value if os.path.isabs(value) else os.path.join(self.base_path, value)

        for key in self.VIDEO_ID_KEYS:
            value = row.get(key)
            if isinstance(value, str) and value:
                candidate = os.path.join(self.base_path, f"{value}.pth")
                if os.path.exists(candidate):
                    return candidate

        raise KeyError(
            f"Could not resolve cache path from metadata row. "
            f"Expected one of {self.CACHE_PATH_KEYS + self.VIDEO_ID_KEYS}, got keys={sorted(row.keys())}"
        )

    @staticmethod
    def _ensure_batch_dim(tensor, expected_ndim_without_batch):
        if tensor.ndim == expected_ndim_without_batch:
            return tensor.unsqueeze(0)
        return tensor

    @classmethod
    def _collate_value(cls, values):
        first = values[0]
        if torch.is_tensor(first):
            return torch.cat(values, dim=0)
        if isinstance(first, dict):
            return {key: cls._collate_value([value[key] for value in values]) for key in first}
        if isinstance(first, tuple):
            return tuple(cls._collate_value([value[idx] for value in values]) for idx in range(len(first)))
        if isinstance(first, list):
            if len(first) == 0:
                return []
            return [cls._collate_value([value[idx] for value in values]) for idx in range(len(first))]
        if all(value == first for value in values):
            return first
        return values

    @classmethod
    def collate_fn(cls, batch):
        return cls._collate_value(batch)

    def _extract_input_latents(self, payload, cache_path):
        fused = payload.get(self.input_latents_key)
        if torch.is_tensor(fused):
            return fused

        missing = [
            key for key in (self.left_latents_key, self.right_latents_key)
            if key not in payload
        ]
        if missing:
            raise KeyError(
                f"Cache sample {cache_path} must contain either `{self.input_latents_key}` "
                f"or both `{self.left_latents_key}`/`{self.right_latents_key}`. Missing: {missing}"
            )

        left = payload[self.left_latents_key]
        right = payload[self.right_latents_key]
        return torch.cat([left, right], dim=-1)

    @staticmethod
    def _detach_tensor(value):
        if torch.is_tensor(value):
            return value.detach()
        return value

    def _normalize_temporal_length(self, stereo_latents, cache_path):
        if self.crop_latent_length is not None:
            current_length = stereo_latents.shape[1]
            if current_length > self.crop_latent_length:
                return stereo_latents[:, :self.crop_latent_length].contiguous()
            if current_length < self.crop_latent_length:
                if current_length <= 0:
                    raise RuntimeError(
                        f"Cache sample {cache_path} has invalid latent length={current_length}; "
                        f"cannot normalize to target latent length={self.crop_latent_length}."
                    )
                pad_length = self.crop_latent_length - current_length
                pad = stereo_latents[:, -1:, ...].repeat(1, pad_length, 1, 1)
                return torch.cat([stereo_latents, pad], dim=1).contiguous()
            return stereo_latents

        if self.expected_latent_length is not None and stereo_latents.shape[1] != self.expected_latent_length:
            raise RuntimeError(
                f"Cache sample {cache_path} latent length mismatch: "
                f"expected {self.expected_latent_length}, got {stereo_latents.shape[1]}."
            )
        return stereo_latents

    def __getitem__(self, data_id):
        cache_path = self.cache_files[data_id % len(self.cache_files)]
        payload = torch.load(cache_path, map_location="cpu")

        if self.context_key not in payload:
            raise KeyError(f"Cache sample {cache_path} is missing required key: {self.context_key}")

        stereo_latents = self._detach_tensor(self._extract_input_latents(payload, cache_path))
        context = self._detach_tensor(payload[self.context_key])
        stereo_latents = self._normalize_temporal_length(stereo_latents, cache_path)

        stereo_latents = self._ensure_batch_dim(stereo_latents, expected_ndim_without_batch=4)
        context = self._ensure_batch_dim(context, expected_ndim_without_batch=2)

        inputs_shared = {
            "input_latents": stereo_latents,
            "cfg_scale": 1,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        inputs_posi = {
            "context": context,
        }
        inputs_nega = {}
        return inputs_shared, inputs_posi, inputs_nega

    def __len__(self):
        base_len = len(self.cache_files)
        if self.max_data_items is not None:
            return min(base_len * self.repeat, self.max_data_items)
        return base_len * self.repeat


def parse_resume_step(lora_checkpoint):
    if not lora_checkpoint:
        return 0
    match = re.search(r"step-(\d+)\.(?:safetensors|state)$", os.path.basename(lora_checkpoint.rstrip("/")))
    if match is None:
        return 0
    return int(match.group(1))


def build_cache_dataset(args, base_path, metadata_path, repeat, max_items=None):
    expected_num_frames = args.cache_num_frames if args.cache_num_frames is not None else args.num_frames
    crop_num_frames = args.num_frames if args.cache_num_frames is not None and args.cache_num_frames != args.num_frames else None
    return StereoLatentCacheDataset(
        base_path=base_path,
        metadata_path=metadata_path,
        repeat=repeat,
        input_latents_key=args.input_latents_key,
        left_latents_key=args.left_latents_key,
        right_latents_key=args.right_latents_key,
        context_key=args.context_key,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        expected_num_frames=expected_num_frames,
        crop_num_frames=crop_num_frames,
        max_data_items=max_items,
    )


def stereo_cache_parser():
    parser = wan_parser()
    parser.description = "Wan2.1 cached-latent LoRA training script for either fused stereo latents or left/right latent pairs."
    parser.add_argument("--input_latents_key", type=str, default="input_latents", help="Key name for fused cached stereo latents when stored as a single tensor.")
    parser.add_argument("--left_latents_key", type=str, default="left_input_latents", help="Key name for cached left-eye latents.")
    parser.add_argument("--right_latents_key", type=str, default="right_input_latents", help="Key name for cached right-eye latents.")
    parser.add_argument("--context_key", type=str, default="context", help="Key name for cached text context embeddings.")
    parser.add_argument("--cache_num_frames", type=int, default=None, help="Source cache frame count to match before optional temporal cropping. Defaults to --num_frames.")
    parser.add_argument("--max_train_items", type=int, default=None, help="Optional cap on number of train cache items after repeat expansion.")
    parser.add_argument("--max_val_items", type=int, default=None, help="Optional cap on number of val cache items after repeat expansion.")
    parser.add_argument("--batch_size_per_gpu", type=int, default=1, help="True per-GPU DataLoader batch size for cached stereo training.")
    parser.add_argument("--val_batch_size_per_gpu", type=int, default=None, help="Validation per-GPU DataLoader batch size. Defaults to --batch_size_per_gpu.")
    parser.add_argument("--resume_state_path", type=str, default=None, help="Optional accelerate/deepspeed training-state directory to resume optimizer/scheduler state.")
    parser.add_argument("--save_training_state", default=False, action="store_true", help="Save accelerator training state alongside LoRA safetensors at each save step.")
    parser.add_argument(
        "--data_seed",
        type=int,
        default=42,
        help="Deterministic sampler seed used for exact dataloader resume and reproducible shuffle order.",
    )
    return parser


if __name__ == "__main__":
    parser = stereo_cache_parser()
    args = parser.parse_args()

    if not args.task.endswith(":train"):
        raise ValueError(
            f"{Path(__file__).name} only supports cached training tasks ending with ':train'. "
            f"Got task={args.task!r}."
        )

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
        dataloader_config=DataLoaderConfiguration(
            use_seedable_sampler=True,
            data_seed=args.data_seed,
        ),
    )

    dataset = build_cache_dataset(
        args,
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        max_items=args.max_train_items,
    )

    val_dataset = None
    if args.val_dataset_base_path is not None or args.val_dataset_metadata_path is not None:
        val_dataset = build_cache_dataset(
            args,
            base_path=args.val_dataset_base_path or args.dataset_base_path,
            metadata_path=args.val_dataset_metadata_path,
            repeat=args.val_dataset_repeat,
            max_items=args.max_val_items,
        )

    if accelerator.is_main_process:
        print(f"[stereo-cache] train samples: {len(dataset)} from {args.dataset_base_path}")
        if val_dataset is not None:
            print(f"[stereo-cache] val samples: {len(val_dataset)} from {args.val_dataset_base_path or args.dataset_base_path}")
        else:
            print("[stereo-cache] validation disabled")

    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        task=args.task,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
    )

    model_logger = ModelLogger(
        output_path=args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        initial_num_steps=max(parse_resume_step(args.lora_checkpoint), parse_resume_step(args.resume_state_path)),
    )

    launch_training_task(
        accelerator,
        dataset=dataset,
        model=model,
        model_logger=model_logger,
        args=args,
        val_dataset=val_dataset,
    )
