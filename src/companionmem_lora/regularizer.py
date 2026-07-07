import torch


class CLoRARegularizer:
    """Fixed subspace regularizer for PEFT LoRA modules.

    PEFT stores lora_A as [r, in_features] and lora_B as [out_features, r].
    For each LoRA module we create fixed orthogonal P_in/P_out matrices and
    penalize projections into those subspaces:
      ||lora_A @ P_in||_F^2 / 2 + ||lora_B.T @ P_out||_F^2 / 2.

    Delta mode snapshots the LoRA weights at construction time and applies the
    same penalty only to the current-stage parameter delta. This keeps previous
    stage memory weights from being repeatedly pulled by the subspace penalty.
    """

    def __init__(
        self,
        model,
        adapter_name="default",
        k=64,
        seed=42,
        delta_from_initial=False,
        p_in_by_dim=None,
        p_in_by_module=None,
        share_subspace_by_dim=True,
        reduction="mean",
    ):
        self.adapter_name = adapter_name
        self.k = k
        self.delta_from_initial = bool(delta_from_initial)
        self.p_in_by_dim = {
            int(dim): tensor.detach().float().cpu().contiguous()
            for dim, tensor in (p_in_by_dim or {}).items()
            if tensor is not None
        }
        self.p_in_by_module = {
            str(name): tensor.detach().float().cpu().contiguous()
            for name, tensor in (p_in_by_module or {}).items()
            if tensor is not None
        }
        self.share_subspace_by_dim = bool(share_subspace_by_dim)
        if reduction not in {"mean", "sum"}:
            raise ValueError("CLoRA reduction must be 'mean' or 'sum'")
        self.reduction = reduction
        self.p_in = {}
        self.p_out = {}
        self.anchor_a = {}
        self.anchor_b = {}
        self._device_cache = {}
        self._cpu_subspace_cache = {}
        self._init_subspaces(model, seed=seed)

    @staticmethod
    def _adapter_key(module_dict, preferred):
        if preferred in module_dict:
            return preferred
        keys = list(module_dict.keys())
        return keys[0] if keys else None

    def _orthogonal_matrix(self, dim, k, generator):
        k_eff = min(int(k), int(dim))
        if k_eff <= 0:
            return None
        cache_key = (int(dim), k_eff)
        if self.share_subspace_by_dim:
            cached = self._cpu_subspace_cache.get(cache_key)
            if cached is not None:
                return cached
        mat = torch.empty(int(dim), k_eff, dtype=torch.float32)
        mat.normal_(generator=generator)
        q, _ = torch.linalg.qr(mat, mode="reduced")
        q.requires_grad_(False)
        q = q.contiguous()
        if self.share_subspace_by_dim:
            self._cpu_subspace_cache[cache_key] = q
        return q

    def _to_weight_device(self, module_name, side, tensor, weight):
        key = (module_name, side, weight.device, weight.dtype)
        cached = self._device_cache.get(key)
        if cached is None:
            cached = tensor.to(device=weight.device, dtype=weight.dtype)
            cached.requires_grad_(False)
            self._device_cache[key] = cached
        return cached

    def _init_subspaces(self, model, seed):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))

        for module_name, module in model.named_modules():
            if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
                continue
            adapter_name = self._adapter_key(module.lora_A, self.adapter_name)
            if adapter_name is None or adapter_name not in module.lora_B:
                continue

            lora_a = module.lora_A[adapter_name].weight
            lora_b = module.lora_B[adapter_name].weight
            if lora_a.ndim != 2 or lora_b.ndim != 2:
                continue

            _, in_dim = lora_a.shape
            out_dim, _ = lora_b.shape
            p_in = self.p_in_by_module.get(module_name)
            if p_in is not None and p_in.shape[0] != int(in_dim):
                raise ValueError(
                    f"p_in_by_module[{module_name!r}] has dim {p_in.shape[0]}, "
                    f"expected {int(in_dim)}"
                )
            if p_in is None:
                p_in = self.p_in_by_dim.get(int(in_dim))
            if p_in is not None:
                p_in = p_in[:, : min(int(self.k), p_in.shape[1])].contiguous()
                p_in.requires_grad_(False)
            else:
                p_in = self._orthogonal_matrix(in_dim, self.k, generator)
            p_out = self._orthogonal_matrix(out_dim, self.k, generator)
            if p_in is None or p_out is None:
                continue
            self.p_in[module_name] = p_in
            self.p_out[module_name] = p_out
            if self.delta_from_initial:
                self.anchor_a[module_name] = (
                    lora_a.detach().float().cpu().clone().contiguous()
                )
                self.anchor_b[module_name] = (
                    lora_b.detach().float().cpu().clone().contiguous()
                )

    def side_losses(self, model):
        losses_a = []
        losses_b = []
        for module_name, module in model.named_modules():
            if module_name not in self.p_in:
                continue
            if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
                continue

            adapter_name = self._adapter_key(module.lora_A, self.adapter_name)
            if adapter_name is None or adapter_name not in module.lora_B:
                continue

            lora_a = module.lora_A[adapter_name].weight
            lora_b = module.lora_B[adapter_name].weight
            p_in = self._to_weight_device(
                module_name,
                "in",
                self.p_in[module_name],
                lora_a,
            )
            p_out = self._to_weight_device(
                module_name,
                "out",
                self.p_out[module_name],
                lora_b,
            )
            if self.delta_from_initial:
                anchor_a = self._to_weight_device(
                    module_name,
                    "anchor_a",
                    self.anchor_a[module_name],
                    lora_a,
                )
                anchor_b = self._to_weight_device(
                    module_name,
                    "anchor_b",
                    self.anchor_b[module_name],
                    lora_b,
                )
                lora_a = lora_a - anchor_a
                lora_b = lora_b - anchor_b

            loss_a = torch.linalg.matrix_norm(lora_a @ p_in, ord="fro").pow(2) / 2
            loss_b = torch.linalg.matrix_norm(lora_b.T @ p_out, ord="fro").pow(2) / 2
            losses_a.append(loss_a.float())
            losses_b.append(loss_b.float())

        if not losses_a or not losses_b:
            return None
        losses_a = torch.stack(losses_a)
        losses_b = torch.stack(losses_b)
        if self.reduction == "sum":
            return losses_a.sum(), losses_b.sum()
        return losses_a.mean(), losses_b.mean()

    def loss(self, model):
        side_losses = self.side_losses(model)
        if side_losses is None:
            return None
        loss_a, loss_b = side_losses
        if self.reduction == "sum":
            return loss_a + loss_b
        return (loss_a + loss_b) / 2
