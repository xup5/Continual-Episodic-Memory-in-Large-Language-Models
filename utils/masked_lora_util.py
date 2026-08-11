import torch
import torch.nn as nn
import math
from typing import Optional, List, Union
from peft import LoraConfig


class MaskedLoraConfig(LoraConfig):
    """
    Configuration class for Masked LoRA that extends the standard PEFT LoraConfig.
    When input_mask_size and output_mask_size are None, behaves exactly like standard LoRA.
    """
    def __init__(
        self,
        input_mask_size: Optional[int] = None,
        output_mask_size: Optional[int] = None,
        mask_strategy: str = "random",
        random_seed: int = 42,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.input_mask_size = input_mask_size
        self.output_mask_size = output_mask_size
        self.mask_strategy = mask_strategy
        self.random_seed = random_seed


def get_masked_lora_model(
    model: nn.Module,
    config: MaskedLoraConfig,
    adapter_name: str = "default",
):
    """
    Wrap a model with masked LoRA layers following PEFT interfaces closely.
    """
    return MaskedLoraPeftModel(model, config, adapter_name)


class MaskedLoraLinear(nn.Module):
    """
    Masked LoRA Linear layer that follows the exact PEFT implementation structure.

    CRITICAL: When mask sizes equal layer dimensions, this MUST behave identically to PEFT LoRA.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        input_mask_size: Optional[int] = None,
        output_mask_size: Optional[int] = None,
        mask_strategy: str = "random",
        init_lora_weights: bool = True,
        random_seed: int = 42,
        **kwargs,
    ) -> None:
        super().__init__()

        # Store PEFT-compatible attributes
        self.base_layer = base_layer
        self.adapter_name = adapter_name

        # Track active adapters (can be a list)
        self.active_adapters = [adapter_name]
        # Store mask strategy for future adapters
        self.mask_strategy = mask_strategy
        # Per-adapter masks (registered as buffers too)
        self.input_masks = {}
        self.output_masks = {}

        # PEFT attributes used internally
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0

        # Introspect base layer shape (Linear or Conv)
        if isinstance(base_layer, nn.Linear):
            self.is_linear = True
            self.in_features = base_layer.in_features
            self.out_features = base_layer.out_features
        elif isinstance(base_layer, nn.Conv2d):
            self.is_linear = False
            self.in_features = base_layer.in_channels * base_layer.kernel_size[0] * base_layer.kernel_size[1]
            self.out_features = base_layer.out_channels
        else:
            raise ValueError(f"Unsupported base layer type for MaskedLoRA: {type(base_layer)}")

        # Mask sizes and standard/ masked mode
        self.input_mask_size = input_mask_size if input_mask_size is not None else self.in_features
        self.output_mask_size = output_mask_size if output_mask_size is not None else self.out_features
        self.is_standard_lora = (self.input_mask_size == self.in_features) and (self.output_mask_size == self.out_features)

        # Containers like PEFT
        self.lora_A = nn.ModuleDict()
        self.lora_B = nn.ModuleDict()
        self.lora_dropout = nn.ModuleDict()
        self.lora_enabled = True

        # Build
        if self.r > 0:
            if self.is_standard_lora:
                print(f"MaskedLoRA: Using FULL dimensions (equivalent to standard LoRA) for {self.in_features}x{self.out_features} (rank {r})")
            else:
                print(f"MaskedLoRA: Masked {self.in_features}x{self.out_features} -> {self.input_mask_size}x{self.output_mask_size} (rank {r})")
                self._create_masks_for_adapter(adapter_name, mask_strategy, random_seed)

            self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights, random_seed)

            self._print_parameter_info()

    def _create_masks_for_adapter(self, adapter_name: str, strategy: str = "random", random_seed: int = 42) -> None:
        """Create and register input/output masks for a specific adapter."""
        torch.manual_seed(random_seed)

        device = self.base_layer.weight.device
        dtype = torch.long

        if strategy == "random":
            input_indices = torch.randperm(self.in_features, device=device, dtype=dtype)[:self.input_mask_size]
            output_indices = torch.randperm(self.out_features, device=device, dtype=dtype)[:self.output_mask_size]
        elif strategy == "first":
            input_indices = torch.arange(self.input_mask_size, device=device, dtype=dtype)
            output_indices = torch.arange(self.output_mask_size, device=device, dtype=dtype)
        elif strategy == "last":
            input_indices = torch.arange(self.in_features - self.input_mask_size, self.in_features, device=device, dtype=dtype)
            output_indices = torch.arange(self.out_features - self.output_mask_size, self.out_features, device=device, dtype=dtype)
        elif strategy == "strided":
            input_stride = max(1, self.in_features // self.input_mask_size)
            output_stride = max(1, self.out_features // self.output_mask_size)
            input_indices = torch.arange(0, self.in_features, input_stride, device=device, dtype=dtype)[:self.input_mask_size]
            output_indices = torch.arange(0, self.out_features, output_stride, device=device, dtype=dtype)[:self.output_mask_size]
        elif strategy == "middle":
            start_in = max(0, (self.in_features - self.input_mask_size) // 2)
            start_out = max(0, (self.out_features - self.output_mask_size) // 2)
            input_indices = torch.arange(start_in, start_in + self.input_mask_size, device=device, dtype=dtype)
            output_indices = torch.arange(start_out, start_out + self.output_mask_size, device=device, dtype=dtype)
        else:
            raise ValueError(f"Unknown mask strategy: {strategy}")

        input_indices = torch.sort(input_indices)[0]
        output_indices = torch.sort(output_indices)[0]

        self.register_buffer(f"input_mask__{adapter_name}", input_indices, persistent=False)
        self.input_masks[adapter_name] = getattr(self, f"input_mask__{adapter_name}")
        self.register_buffer(f"output_mask__{adapter_name}", output_indices, persistent=False)
        self.output_masks[adapter_name] = getattr(self, f"output_mask__{adapter_name}")

        print(f"  Mask strategy: {strategy}")
        print(f"  Input mask: {len(input_indices)} dims, range [{input_indices[0]}, {input_indices[-1]}]")
        print(f"  Output mask: {len(output_indices)} dims, range [{output_indices[0]}, {output_indices[-1]}]")

    def update_layer(self, adapter_name: str, r: int, lora_alpha: int, lora_dropout: float, init_lora_weights: bool, random_seed: int = 42):
        """Add a LoRA adapter to this layer (following PEFT pattern)."""
        if r <= 0:
            raise ValueError(f"Rank must be positive, got r={r}")

        if not self.is_standard_lora and adapter_name not in self.input_masks:
            self._create_masks_for_adapter(adapter_name, self.mask_strategy, random_seed)
        self.lora_dropout[adapter_name] = nn.Dropout(p=lora_dropout)

        device = self.base_layer.weight.device
        dtype = torch.float32

        in_dim = self.input_mask_size if not self.is_standard_lora else self.in_features
        out_dim = self.output_mask_size if not self.is_standard_lora else self.out_features

        self.lora_A[adapter_name] = nn.Linear(in_dim, r, bias=False, device=device, dtype=dtype)
        self.lora_B[adapter_name] = nn.Linear(r, out_dim, bias=False, device=device, dtype=dtype)

        self.scaling = lora_alpha / r

        if init_lora_weights:
            nn.init.kaiming_uniform_(self.lora_A[adapter_name].weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[adapter_name].weight)

        for p in self.lora_A[adapter_name].parameters():
            p.requires_grad = True
        for p in self.lora_B[adapter_name].parameters():
            p.requires_grad = True

    def _print_parameter_info(self):
        """Print parameter count information."""
        lora_a_params = self.input_mask_size * self.r
        lora_b_params = self.r * self.output_mask_size
        total_lora_params = lora_a_params + lora_b_params

        standard_lora_params = self.in_features * self.r + self.r * self.out_features
        full_layer_params = self.in_features * self.out_features

        reduction_vs_standard = (1 - total_lora_params / standard_lora_params) * 100 if not self.is_standard_lora else 0
        efficiency_vs_full = (total_lora_params / full_layer_params) * 100

        print(f"  LoRA params: {total_lora_params:,} (A: {lora_a_params:,}, B: {lora_b_params:,})")
        if not self.is_standard_lora:
            print(f"  vs standard LoRA: {reduction_vs_standard:.2f}% fewer params")
        print(f"  vs full layer: {efficiency_vs_full:.4f}% of full layer params")

    def forward(self, x, *args, **kwargs):
        """
        Forward pass combining base layer output with (masked) LoRA output.
        This matches PEFT math when in standard mode and extends it with masks otherwise.
        """
        result = self.base_layer(x, *args, **kwargs)

        if not self.lora_enabled or self.r == 0:
            return result

        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A.keys():
                continue

            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]

            if self.is_standard_lora:
                x_dropout = dropout(x)
                x_dropout_f32 = x_dropout.to(lora_A.weight.dtype)
                lora_result = lora_B(lora_A(x_dropout_f32)) * self.scaling
                lora_result = lora_result.to(result.dtype)
                result = result + lora_result
            else:
                x_dropout = dropout(x)

                x_masked = x_dropout.index_select(dim=-1, index=self.input_masks[active_adapter])

                x_masked_f32 = x_masked.to(lora_A.weight.dtype)
                lora_intermediate = lora_A(x_masked_f32)
                lora_result_masked = lora_B(lora_intermediate) * self.scaling

                lora_result_full = torch.zeros_like(result)
                lora_result_masked = lora_result_masked.to(result.dtype)
                lora_result_full.index_add_(dim=-1, index=self.output_masks[active_adapter], source=lora_result_masked)

                result = result + lora_result_full

        return result

    def enable_adapters(self, enabled: bool):
        """Enable or disable LoRA adapters."""
        self.lora_enabled = enabled

    def set_adapter(self, adapter_names: Union[str, List[str]]):
        """Set active adapters (compatibility with PEFT interface)."""
        if isinstance(adapter_names, str):
            adapter_names = [adapter_names]
        seen = set()
        valid = []
        for n in (adapter_names or []):
            if n in self.lora_A and n not in seen:
                valid.append(n)
                seen.add(n)
        if not valid and self.adapter_name in self.lora_A:
            valid = [self.adapter_name]
        self.active_adapters = valid

    def materialize_lora_weight_delta(self, adapter_names: Optional[Union[str, List[str]]] = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Compute the full weight delta (out_features x in_features) for the specified adapters.

        If adapter_names is None, merges all available adapters in this module.
        """
        if isinstance(adapter_names, str):
            adapter_names = [adapter_names]
        if adapter_names is None:
            adapter_names = list(self.lora_A.keys())

        device = self.base_layer.weight.device
        delta_full = torch.zeros((self.out_features, self.in_features), device=device, dtype=dtype)

        for name in adapter_names:
            if name not in self.lora_A:
                continue
            A = self.lora_A[name].weight.to(dtype)  # [r, in_dim]
            B = self.lora_B[name].weight.to(dtype)  # [out_dim, r]
            delta_masked = (B @ A) * self.scaling   # [out_dim, in_dim]

            if self.is_standard_lora:
                delta_full = delta_full + delta_masked
            else:
                out_idx = self.output_masks[name]
                in_idx = self.input_masks[name]
                ii, jj = torch.meshgrid(out_idx, in_idx, indexing="ij")
                delta_full.index_put_((ii, jj), delta_masked, accumulate=True)

        return delta_full


class MaskedLoraPeftModel(torch.nn.Module):
    """
    PEFT-compatible wrapper for models with MaskedLoRA layers.
    Provides the same interface as PEFT models for seamless integration.
    """

    def __init__(self, model: nn.Module, config: MaskedLoraConfig, adapter_name: str = "default"):
        super().__init__()

        self.base_model = model
        self.peft_config = {adapter_name: config}
        self.adapter_name = adapter_name

        if hasattr(model, 'config'):
            self.config = model.config
        else:
            self.config = config

        self._is_masked = not (
            config.input_mask_size is None and config.output_mask_size is None
        )

        self.model = model
        for p in self.model.parameters():
            p.requires_grad = False
        self._apply_adapters(config, adapter_name)

    def _apply_adapters(self, config: MaskedLoraConfig, adapter_name: str):
        """
        Replace Linear/Conv2d layers with MaskedLoraLinear wrappers,
        following PEFT's approach.
        """
        target = set(getattr(config, "target_modules", []) or [])
        for name, module in list(self.model.named_modules()):
            if isinstance(module, (nn.Linear, nn.Conv2d)) and module is not self.model:
                if target and name not in target:
                    continue
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                parent = self._resolve_parent_module(self.model, parent_name)

                wrapped = MaskedLoraLinear(
                    base_layer=module,
                    adapter_name=adapter_name,
                    r=config.r,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    input_mask_size=config.input_mask_size,
                    output_mask_size=config.output_mask_size,
                    mask_strategy=config.mask_strategy,
                    init_lora_weights=True,
                    random_seed=config.random_seed,
                )

                setattr(parent, child_name, wrapped)

    def _resolve_parent_module(self, root: nn.Module, dotted: str) -> nn.Module:
        if not dotted:
            return root
        cur = root
        for part in dotted.split("."):
            cur = getattr(cur, part)
        return cur

    def tie_weights(self):
        self.model.tie_weights()
        return self

    def to(self, *args, **kwargs):
        self.model.to(*args, **kwargs)
        return self

    def cuda(self):
        self.model.cuda()
        return self

    def parameters(self):
        return self.model.parameters()

    def named_parameters(self):
        return self.model.named_parameters()

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

    def save_pretrained(self, *args, **kwargs):
        if hasattr(self.model, 'save_pretrained'):
            return self.model.save_pretrained(*args, **kwargs)
        else:
            raise NotImplementedError("save_pretrained not implemented for masked LoRA")

    def set_adapter(self, adapter_names):
        """Set active adapter."""
        if self._is_masked:
            for _, module in self.model.named_modules():
                if isinstance(module, MaskedLoraLinear):
                    module.set_adapter(adapter_names)
        else:
            if hasattr(self.model, "set_adapter"):
                self.model.set_adapter(adapter_names)

    def enable_adapter_layers(self):
        """Enable adapter layers."""
        for _, module in self.model.named_modules():
            if isinstance(module, MaskedLoraLinear):
                module.enable_adapters(True)

    def disable_adapter_layers(self):
        """Disable adapter layers."""
        for _, module in self.model.named_modules():
            if isinstance(module, MaskedLoraLinear):
                module.enable_adapters(False)

    def merge_and_unload(self, adapter_names: Optional[Union[str, List[str]]] = None, merge_dtype: torch.dtype = torch.float32, unload: bool = True):
        """Merge LoRA weights into the base model weights and optionally replace wrappers with base layers.

        - adapter_names: which adapters to merge. If None, merges all adapters present in each layer.
        - merge_dtype: dtype to use for the merge computation (default float32).
        - unload: if True (default), replace each MaskedLoraLinear wrapper with its underlying base layer.

        Returns the underlying base model if unload=True, else returns self.
        """
        modules = list(self.model.named_modules())
        for name, module in modules:
            if not isinstance(module, MaskedLoraLinear):
                continue

            delta_full_2d = module.materialize_lora_weight_delta(adapter_names=adapter_names, dtype=merge_dtype)

            if isinstance(module.base_layer, nn.Linear):
                module.base_layer.weight.data.add_(delta_full_2d.to(module.base_layer.weight.dtype))
            elif isinstance(module.base_layer, nn.Conv2d):
                k_h, k_w = module.base_layer.kernel_size
                in_ch = module.base_layer.in_channels
                delta_conv = delta_full_2d.view(module.base_layer.out_channels, in_ch, k_h, k_w)
                module.base_layer.weight.data.add_(delta_conv.to(module.base_layer.weight.dtype))
            else:
                raise ValueError(f"Unsupported base layer type during merge: {type(module.base_layer)}")

            if unload:
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                parent = self._resolve_parent_module(self.model, parent_name)
                setattr(parent, child_name, module.base_layer)
            else:
                module.enable_adapters(False)

        return self.model if unload else self

    def unload(self, unload: bool = True):
        """Unload LoRA weights from the base model weights and optionally replace wrappers with base layers.

        Returns the underlying base model if unload=True, else returns self.
        """
        modules = list(self.model.named_modules())
        for name, module in modules:
            if not isinstance(module, MaskedLoraLinear):
                continue

            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = self._resolve_parent_module(self.model, parent_name)
            setattr(parent, child_name, module.base_layer)

        return self.model if unload else self
