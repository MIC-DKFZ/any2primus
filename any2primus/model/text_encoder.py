from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .lora import LoRALinear, count_lora_parameters


@dataclass(frozen=True)
class TextBackboneSpec:
    """A supported report encoder and the integration details it needs."""

    hf_name: str
    family: str
    default_pool: str
    approx_params_b: float
    description: str


# Keep this public mapping string-valued for backwards compatibility with code
# that imports it to resolve aliases. ``TEXT_BACKBONE_SPECS`` carries the
# implementation-specific details used below.
TEXT_BACKBONE_SPECS = {
    # BioViL's contrastively-trained chest-radiology encoder. It is intentionally
    # loaded with BertModel below to bypass the repo's fragile custom AutoModel.
    "cxr_bert": TextBackboneSpec(
        "microsoft/BiomedVLP-CXR-BERT-specialized",
        "bert",
        "cls",
        0.1,
        "BioViL CXR-BERT specialized for chest radiology and image-text alignment",
    ),
    # BiomedBERT is the current Microsoft identifier for the PubMedBERT model
    # family and preserves the pre-existing ``biomedbert`` experiment alias.
    "biomedbert": TextBackboneSpec(
        "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        "bert",
        "cls",
        0.1,
        "PubMedBERT/BiomedBERT pretrained on biomedical abstracts and full text",
    ),
    "radbert": TextBackboneSpec(
        "StanfordAIMI/RadBERT",
        "bert",
        "cls",
        0.1,
        "BioBERT continually pretrained on radiology reports",
    ),
    "medcpt_query": TextBackboneSpec(
        "ncbi/MedCPT-Query-Encoder",
        "bert",
        "cls",
        0.1,
        "Biomedical dense-retrieval query encoder (MedCPT)",
    ),
    # Deliberately cap the general-purpose arm at 0.6B. The 4B and 8B Qwen
    # variants are not appropriate next to a 96-slice ViT-L on 40-GB cards.
    "qwen3_embedding_0_6b": TextBackboneSpec(
        "Qwen/Qwen3-Embedding-0.6B",
        "qwen3",
        "last_token",
        0.6,
        "Qwen3 embedding model; instruction-aware, 1024-dim last-token embeddings",
    ),
}

TEXT_BACKBONE_REGISTRY = {name: spec.hf_name for name, spec in TEXT_BACKBONE_SPECS.items()}


class LoRATextEncoder(nn.Module):
    """Frozen report encoder with attention-LoRA adapters.

    The medical BERT arms all use the exact same adaptation budget: rank-8 LoRA
    on Q/K/V/output attention projections. ``qwen3_embedding_0_6b`` uses the
    analogous Q/K/V/O projections of its decoder layers. Therefore backbone
    identity, rather than full fine-tuning capacity, is what varies in the text
    encoder experiment.

    ``pool='auto'`` chooses the model-card-compatible default: ``[CLS]`` for the
    BERT family and the final non-padding token for Qwen3 embedding. A fixed
    instruction can optionally be prepended at tokenisation time; it is intended
    for Qwen's instruction-aware embedding objective and should be left unset for
    the BERT controls.
    """

    def __init__(
        self,
        model_name: str = "cxr_bert",
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        pretrained: bool = True,
        max_length: int = 256,
        grad_checkpointing: bool = False,
        pool: str = "auto",
        instruction: str | None = None,
    ):
        super().__init__()
        from transformers import (
            AutoConfig,
            AutoModel,
            AutoTokenizer,
            BertConfig,
            BertModel,
            BertTokenizerFast,
        )

        spec = TEXT_BACKBONE_SPECS.get(model_name)
        if spec is None:
            spec = TextBackboneSpec(model_name, "auto", "cls", 0.0, "custom Hugging Face model")
        self.model_name = model_name
        self.hf_name = spec.hf_name
        self.family = spec.family
        self.max_length = max_length
        self.pool = spec.default_pool if pool == "auto" else pool
        self.instruction = instruction

        if self.family == "bert":
            # CXR-BERT's repo advertises custom code, but its base model and
            # tokenizer are regular BERT. Bypassing the unused custom head keeps
            # the existing CXR-BERT checkpoint format and avoids trust_remote_code.
            self.tokenizer = BertTokenizerFast.from_pretrained(self.hf_name)
            if pretrained:
                self.bert = BertModel.from_pretrained(self.hf_name, add_pooling_layer=False)
            else:
                self.bert = BertModel(
                    BertConfig.from_pretrained(self.hf_name), add_pooling_layer=False
                )
        else:
            tokenizer_kwargs = {"padding_side": "left"} if self.family == "qwen3" else {}
            self.tokenizer = AutoTokenizer.from_pretrained(self.hf_name, **tokenizer_kwargs)
            # Decoder-only models need a padding id for batched, left-padded input.
            # Reusing eos avoids adding an untrained vocabulary row.
            if self.tokenizer.pad_token_id is None:
                if self.tokenizer.eos_token_id is None:
                    raise ValueError(
                        f"{self.hf_name} has neither pad_token_id nor eos_token_id; "
                        "cannot build padded report batches."
                    )
                self.tokenizer.pad_token = self.tokenizer.eos_token

            if pretrained:
                # The Qwen repository stores bf16 weights. ``torch_dtype='auto'`` keeps
                # that compact representation instead of silently expanding
                # the frozen 0.6B backbone to fp32 on the GPU.
                load_kwargs = {"torch_dtype": "auto"} if self.family == "qwen3" else {}
                self.bert = AutoModel.from_pretrained(self.hf_name, **load_kwargs)
            else:
                config = AutoConfig.from_pretrained(self.hf_name)
                init_kwargs = {"torch_dtype": torch.bfloat16} if self.family == "qwen3" else {}
                self.bert = AutoModel.from_config(config, **init_kwargs)
            model_type = getattr(self.bert.config, "model_type", None)
            if model_type == "qwen3":
                self.family = "qwen3"
                if pool == "auto":
                    self.pool = "last_token"
                self.tokenizer.padding_side = "left"
            elif model_type == "bert":
                self.family = "bert"

        if self.pool not in {"cls", "mean", "last_token"}:
            raise ValueError("text pool must be one of: auto, cls, mean, last_token")
        if self.family == "qwen3" and self.pool != "last_token":
            raise ValueError(
                "Qwen3 embedding models require text_pool='last_token'; "
                "[CLS] and mean pooling are not their trained embedding interface."
            )

        self.embed_dim: int = self.bert.config.hidden_size

        # Freeze every base weight before wrapping attention projections. The
        # LoRA modules added below are the only trainable text-backbone weights.
        for parameter in self.bert.parameters():
            parameter.requires_grad_(False)
        if lora_rank > 0:
            self.lora_module_names = self._inject_lora(lora_rank, lora_alpha)
        elif lora_rank == 0:
            self.lora_module_names = ()
        else:
            raise ValueError(f"text LoRA rank must be non-negative, got {lora_rank}")

        if grad_checkpointing:
            # Decoder cache is incompatible with activation checkpointing and is
            # never useful for full-sequence embedding extraction.
            if hasattr(self.bert.config, "use_cache"):
                self.bert.config.use_cache = False
            self.bert.gradient_checkpointing_enable()

    def _inject_lora(self, rank: int, alpha: float) -> tuple[str, ...]:
        """Wrap the family-specific attention projections with ``LoRALinear``."""
        if rank <= 0:
            raise ValueError(f"text LoRA rank must be positive, got {rank}")

        if self.family == "bert":
            suffixes = (
                "attention.self.query",
                "attention.self.key",
                "attention.self.value",
                "attention.output.dense",
            )

            def is_target(name: str) -> bool:
                return name.endswith(suffixes)

        elif self.family == "qwen3":
            suffixes = ("q_proj", "k_proj", "v_proj", "o_proj")

            def is_target(name: str) -> bool:
                return ".self_attn." in name and name.endswith(suffixes)

        else:
            raise ValueError(
                f"Unsupported text encoder architecture for {self.hf_name!r}. "
                "Use one of: " + ", ".join(TEXT_BACKBONE_REGISTRY)
            )

        targets = [
            (name, module)
            for name, module in self.bert.named_modules()
            if isinstance(module, nn.Linear) and is_target(name)
        ]
        if not targets:
            raise RuntimeError(
                f"Found no {self.family} attention projections in {self.hf_name!r}; "
                "refusing to continue with a frozen, unadapted text tower."
            )

        for name, linear in targets:
            parent_name, attr = name.rsplit(".", 1)
            parent = self.bert.get_submodule(parent_name)
            setattr(parent, attr, LoRALinear(linear, rank, alpha))
        return tuple(name for name, _ in targets)

    # ------------------------------------------------------------------

    @torch.no_grad()
    def tokenize(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Tokenize report strings to CPU tensors with the model's padding side."""
        texts = list(texts)
        if self.instruction:
            texts = [f"Instruct: {self.instruction}\nQuery: {text}" for text in texts]
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    @staticmethod
    def _last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pool Qwen embeddings from the last non-padding token."""
        left_padded = bool(attention_mask[:, -1].all())
        if left_padded:
            return hidden[:, -1]
        positions = attention_mask.sum(dim=1).sub(1).clamp_min(0)
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), positions]

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return one unnormalised report representation per input report."""
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        if self.pool == "mean":
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
        if self.pool == "last_token":
            return self._last_token_pool(hidden, attention_mask)
        return hidden[:, 0]

    def lora_parameter_count(self) -> int:
        return count_lora_parameters(self)

    def summary(self) -> str:
        """Compact run-log description, including the selected embedding interface."""
        return (
            f"{self.model_name} ({self.hf_name}; {self.family}; pool={self.pool}; "
            f"max_len={self.max_length}; {len(self.lora_module_names)} LoRA projections)"
        )
