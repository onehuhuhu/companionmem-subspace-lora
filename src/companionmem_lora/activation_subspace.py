import torch
from torch.utils.data import DataLoader


def _first_parameter_device(model):
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _orthogonal_random(dim, k, seed):
    k_eff = min(int(k), int(dim))
    if k_eff <= 0:
        return torch.empty(int(dim), 0, dtype=torch.float32)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    mat = torch.empty(int(dim), k_eff, dtype=torch.float32)
    mat.normal_(generator=generator)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q.contiguous()


def _hybrid_mas_subspace(x, pca_k, random_k, seed, center=True):
    dim = int(x.shape[-1])
    parts = []

    pca_k_eff = min(int(pca_k), dim, int(x.shape[0]))
    if pca_k_eff > 0:
        x = x.float()
        if center:
            x = x - x.mean(dim=0, keepdim=True)
        try:
            _, _, v = torch.pca_lowrank(x, q=pca_k_eff, center=False)
            p_pca = v[:, :pca_k_eff].contiguous()
        except RuntimeError:
            _, _, vh = torch.linalg.svd(x, full_matrices=False)
            p_pca = vh[:pca_k_eff].T.contiguous()
        q_pca, _ = torch.linalg.qr(p_pca, mode="reduced")
        parts.append(q_pca[:, :pca_k_eff].contiguous())

    random_k_eff = min(int(random_k), dim)
    if random_k_eff > 0:
        p_rand = _orthogonal_random(dim, random_k_eff, seed)
        if parts:
            p_existing = torch.cat(parts, dim=1)
            p_rand = p_rand - p_existing @ (p_existing.T @ p_rand)
        q_rand, _ = torch.linalg.qr(p_rand, mode="reduced")
        parts.append(q_rand[:, :random_k_eff].contiguous())

    if not parts:
        return None

    p = torch.cat(parts, dim=1)
    q, _ = torch.linalg.qr(p, mode="reduced")
    return q[:, : p.shape[1]].contiguous()


def build_mas_input_subspaces(
    model,
    dataset,
    collator,
    probe_module,
    pca_k,
    random_k,
    max_tokens,
    center_activations,
    seed,
):
    probe_names = {name.strip() for name in str(probe_module).split(",") if name.strip()}
    if not probe_names or int(pca_k) <= 0:
        return {}

    samples_by_dim = {}
    remaining = int(max_tokens)
    handles = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    def hook(_module, inputs):
        nonlocal remaining
        if remaining <= 0 or not inputs:
            return
        x = inputs[0]
        if not torch.is_tensor(x):
            return
        x = x.detach()
        if x.ndim == 3:
            x = x.reshape(-1, x.shape[-1])
        elif x.ndim != 2:
            return
        take = min(remaining, int(x.shape[0]))
        if take <= 0:
            return
        if int(x.shape[0]) > take:
            idx = torch.randperm(int(x.shape[0]), device=x.device)[:take]
            x = x.index_select(0, idx)
        samples_by_dim.setdefault(int(x.shape[-1]), []).append(x.float().cpu())
        remaining -= take

    for module_name, module in model.named_modules():
        if module_name.rsplit(".", 1)[-1] in probe_names:
            handles.append(module.register_forward_pre_hook(hook))

    if not handles:
        print(f"WARNING: MAS-LoRA did not find probe modules: {sorted(probe_names)}")
        return {}

    was_training = model.training
    device = _first_parameter_device(model)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collator)
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                batch = {
                    key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
                model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask"),
                )
                if remaining <= 0:
                    break
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()

    p_in_by_dim = {}
    for dim, chunks in samples_by_dim.items():
        x = torch.cat(chunks, dim=0)
        if x.shape[0] > max_tokens:
            idx = torch.randperm(x.shape[0], generator=generator)[: int(max_tokens)]
            x = x.index_select(0, idx)
        p = _hybrid_mas_subspace(
            x,
            pca_k=pca_k,
            random_k=random_k,
            seed=int(seed) + int(dim),
            center=bool(center_activations),
        )
        if p is not None:
            p_in_by_dim[int(dim)] = p
            print(
                "MAS-LoRA input subspace: "
                f"hidden_dim={dim}, sampled_tokens={x.shape[0]}, "
                f"pca_k={pca_k}, random_k={random_k}, final_k={p.shape[1]}"
            )

    return p_in_by_dim


def build_sa_input_subspaces_by_module(
    model,
    dataset,
    collator,
    target_modules,
    pca_k,
    random_k,
    max_tokens_per_module,
    center_activations,
    seed,
):
    """Build per-module activation/PCA input subspaces for SA-CLoRA.

    Each target module gets its own top-PCA input basis. This is closer to the
    sensitivity-aware idea than the older MAS helper, which shares a basis by
    hidden dimension.
    """

    target_names = {name.strip() for name in str(target_modules).split(",") if name.strip()}
    if not target_names or (int(pca_k) <= 0 and int(random_k) <= 0):
        return {}

    samples_by_module = {}
    remaining_by_module = {}
    handles = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    def make_hook(module_name):
        def hook(_module, inputs):
            remaining = remaining_by_module.get(module_name, int(max_tokens_per_module))
            if remaining <= 0 or not inputs:
                return
            x = inputs[0]
            if not torch.is_tensor(x):
                return
            x = x.detach()
            if x.ndim == 3:
                x = x.reshape(-1, x.shape[-1])
            elif x.ndim != 2:
                return
            take = min(remaining, int(x.shape[0]))
            if take <= 0:
                return
            if int(x.shape[0]) > take:
                idx = torch.randperm(int(x.shape[0]), device=x.device)[:take]
                x = x.index_select(0, idx)
            samples_by_module.setdefault(module_name, []).append(x.float().cpu())
            remaining_by_module[module_name] = remaining - take

        return hook

    for module_name, module in model.named_modules():
        if module_name.rsplit(".", 1)[-1] in target_names:
            remaining_by_module[module_name] = int(max_tokens_per_module)
            handles.append(module.register_forward_pre_hook(make_hook(module_name)))

    if not handles:
        print(f"WARNING: SA-CLoRA did not find target modules: {sorted(target_names)}")
        return {}

    was_training = model.training
    device = _first_parameter_device(model)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collator)
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                batch = {
                    key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
                model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask"),
                )
                if remaining_by_module and all(value <= 0 for value in remaining_by_module.values()):
                    break
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()

    p_in_by_module = {}
    for module_name, chunks in samples_by_module.items():
        x = torch.cat(chunks, dim=0)
        if x.shape[0] > max_tokens_per_module:
            idx = torch.randperm(x.shape[0], generator=generator)[: int(max_tokens_per_module)]
            x = x.index_select(0, idx)
        p = _hybrid_mas_subspace(
            x,
            pca_k=pca_k,
            random_k=random_k,
            seed=int(seed) + sum(ord(ch) for ch in module_name),
            center=bool(center_activations),
        )
        if p is not None:
            p_in_by_module[module_name] = p
            print(
                "SA-CLoRA input subspace: "
                f"module={module_name}, sampled_tokens={x.shape[0]}, "
                f"pca_k={pca_k}, random_k={random_k}, final_k={p.shape[1]}"
            )

    return p_in_by_module
