import hashlib

import torch
from torch.utils.data import DataLoader


def _first_parameter_device(model):
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _adapter_key(module_dict, preferred):
    if preferred in module_dict:
        return preferred
    keys = list(module_dict.keys())
    return keys[0] if keys else None


def _stable_seed(seed, text):
    digest = hashlib.sha256(str(text).encode("utf-8")).digest()
    return int(seed) + int.from_bytes(digest[:4], byteorder="little")


def _target_leaf_names(target_modules):
    return {name.strip() for name in str(target_modules).split(",") if name.strip()}


def _iter_target_lora_modules(model, target_modules, adapter_name):
    target_names = _target_leaf_names(target_modules)
    for module_name, module in model.named_modules():
        if target_names and module_name.rsplit(".", 1)[-1] not in target_names:
            continue
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue
        adapter = _adapter_key(module.lora_A, adapter_name)
        if adapter is None or adapter not in module.lora_B:
            continue
        lora_a = module.lora_A[adapter].weight
        if lora_a.ndim != 2:
            continue
        yield module_name, module, adapter


def _orthogonal_random(dim, k, seed):
    k_eff = min(int(k), int(dim))
    if k_eff <= 0:
        return torch.empty(int(dim), 0, dtype=torch.float32)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    matrix = torch.randn(int(dim), k_eff, generator=generator, dtype=torch.float32)
    q, _ = torch.linalg.qr(matrix, mode="reduced")
    return q[:, :k_eff].contiguous()


def _complete_basis(basis, dim, k, seed, random_fill=True):
    k_eff = min(int(k), int(dim))
    if k_eff <= 0:
        return None
    if basis is None or basis.numel() == 0:
        basis = torch.empty(int(dim), 0, dtype=torch.float32)
    else:
        basis = basis.float().cpu()
        if int(basis.shape[0]) != int(dim):
            raise ValueError(f"Basis input dim {basis.shape[0]} != expected {dim}")
        q, _ = torch.linalg.qr(basis, mode="reduced")
        basis = q[:, : min(k_eff, q.shape[1])].contiguous()

    if basis.shape[1] >= k_eff or not random_fill:
        return basis[:, :k_eff].contiguous()

    needed = k_eff - int(basis.shape[1])
    random_basis = _orthogonal_random(dim, needed, seed)
    if basis.shape[1] > 0:
        random_basis = random_basis - basis @ (basis.T @ random_basis)
    q_rand, _ = torch.linalg.qr(random_basis, mode="reduced")
    completed = torch.cat((basis, q_rand[:, :needed]), dim=1)
    return completed[:, :k_eff].contiguous()


def _basis_from_rows(rows, k, seed, random_fill=True, eps=1e-7):
    if rows is None or rows.numel() == 0:
        return None, None
    rows = rows.float().cpu()
    dim = int(rows.shape[1])
    norms = rows.norm(dim=1)
    rows = rows[norms > float(eps)]
    if rows.numel() == 0:
        return _complete_basis(None, dim, k, seed, random_fill=random_fill), None
    try:
        _, singular_values, vh = torch.linalg.svd(rows, full_matrices=False)
    except RuntimeError:
        _, singular_values, vh = torch.pca_lowrank(
            rows,
            q=min(int(k), int(rows.shape[0]), int(rows.shape[1])),
            center=False,
        )
        vh = vh.T
    if singular_values.numel() == 0:
        basis = None
    else:
        threshold = float(eps) * max(float(singular_values[0].item()), 1.0)
        rank = int((singular_values > threshold).sum().item())
        rank = min(rank, int(k), int(vh.shape[0]))
        basis = vh[:rank].T.contiguous() if rank > 0 else None
    completed = _complete_basis(basis, dim, k, seed, random_fill=random_fill)
    return completed, singular_values.detach().float().cpu()


def build_update_svd_input_subspaces(
    model,
    target_modules,
    k,
    seed,
    adapter_name="default",
    random_fill=True,
    eps=1e-7,
):
    """Build input subspaces from the current adapter's historical row space.

    For a LoRA update Delta W = B A, the non-zero right singular directions of
    Delta W lie in the row space of A. We use that row space as a cheap
    update-SVD proxy and optionally fill the remaining columns with random
    orthogonal directions so k matches the random/PCA baselines.
    """

    p_in_by_module = {}
    for module_name, module, adapter in _iter_target_lora_modules(
        model,
        target_modules,
        adapter_name,
    ):
        lora_a = module.lora_A[adapter].weight.detach().float().cpu()
        basis, singular_values = _basis_from_rows(
            lora_a,
            k=k,
            seed=_stable_seed(seed, module_name),
            random_fill=random_fill,
            eps=eps,
        )
        if basis is None:
            continue
        p_in_by_module[module_name] = basis
        nonzero = 0
        if singular_values is not None and singular_values.numel() > 0:
            threshold = float(eps) * max(float(singular_values[0].item()), 1.0)
            nonzero = int((singular_values > threshold).sum().item())
        print(
            "Update-SVD input subspace: "
            f"module={module_name}, adapter_rank={lora_a.shape[0]}, "
            f"nonzero_row_rank={nonzero}, final_k={basis.shape[1]}, "
            f"random_fill={int(bool(random_fill))}"
        )
    return p_in_by_module


def _collect_lora_a_gradient_rows(
    model,
    dataset,
    collator,
    target_modules,
    max_batches,
    adapter_name,
):
    rows_by_module = {
        module_name: []
        for module_name, _, _ in _iter_target_lora_modules(
            model,
            target_modules,
            adapter_name,
        )
    }
    if not rows_by_module:
        return {}

    was_training = model.training
    device = _first_parameter_device(model)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collator)
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= int(max_batches):
                break
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            for module_name, module, adapter in _iter_target_lora_modules(
                model,
                target_modules,
                adapter_name,
            ):
                grad = module.lora_A[adapter].weight.grad
                if grad is not None:
                    rows_by_module[module_name].append(grad.detach().float().cpu())
            model.zero_grad(set_to_none=True)
    finally:
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        module_name: torch.cat(chunks, dim=0)
        for module_name, chunks in rows_by_module.items()
        if chunks
    }


def build_historical_fisher_input_subspaces(
    model,
    old_dataset,
    collator,
    target_modules,
    k,
    max_batches,
    seed,
    adapter_name="default",
    random_fill=True,
    eps=1e-7,
):
    """Build input subspaces from adapter-gradient Fisher row sketches."""

    rows_by_module = _collect_lora_a_gradient_rows(
        model=model,
        dataset=old_dataset,
        collator=collator,
        target_modules=target_modules,
        max_batches=max_batches,
        adapter_name=adapter_name,
    )
    p_in_by_module = {}
    for module_name, rows in rows_by_module.items():
        basis, singular_values = _basis_from_rows(
            rows,
            k=k,
            seed=_stable_seed(seed, module_name),
            random_fill=random_fill,
            eps=eps,
        )
        if basis is None:
            continue
        p_in_by_module[module_name] = basis
        top_sv = float(singular_values[0].item()) if singular_values is not None and singular_values.numel() else 0.0
        print(
            "Historical-Fisher input subspace: "
            f"module={module_name}, gradient_rows={rows.shape[0]}, "
            f"top_singular_value={top_sv:.4g}, final_k={basis.shape[1]}, "
            f"random_fill={int(bool(random_fill))}"
        )
    return p_in_by_module


def build_contrastive_fisher_input_subspaces(
    model,
    old_dataset,
    new_dataset,
    collator,
    target_modules,
    k,
    max_batches,
    candidate_multiplier,
    seed,
    adapter_name="default",
    random_fill=True,
    eps=1e-7,
):
    """Build directions important for old loss and relatively weak for new loss.

    We compute top old adapter-gradient directions, score each by
    old_energy / (new_energy + eps), and keep the highest-ratio directions.
    This is a low-rank approximation of a contrastive Fisher generalized
    eigenproblem without materializing full hidden-size covariance matrices.
    """

    old_rows_by_module = _collect_lora_a_gradient_rows(
        model=model,
        dataset=old_dataset,
        collator=collator,
        target_modules=target_modules,
        max_batches=max_batches,
        adapter_name=adapter_name,
    )
    new_rows_by_module = _collect_lora_a_gradient_rows(
        model=model,
        dataset=new_dataset,
        collator=collator,
        target_modules=target_modules,
        max_batches=max_batches,
        adapter_name=adapter_name,
    )
    p_in_by_module = {}
    candidate_k = max(int(k), int(k) * max(int(candidate_multiplier), 1))
    for module_name, old_rows in old_rows_by_module.items():
        new_rows = new_rows_by_module.get(module_name)
        if new_rows is None or new_rows.numel() == 0:
            continue
        old_rows = old_rows.float().cpu()
        new_rows = new_rows.float().cpu()
        try:
            _, singular_values, vh = torch.linalg.svd(old_rows, full_matrices=False)
        except RuntimeError:
            _, singular_values, v = torch.pca_lowrank(
                old_rows,
                q=min(candidate_k, int(old_rows.shape[0]), int(old_rows.shape[1])),
                center=False,
            )
            vh = v.T
        if singular_values.numel() == 0:
            continue
        rank = min(candidate_k, int(vh.shape[0]), int(singular_values.numel()))
        candidates = vh[:rank].T.contiguous()
        old_energy = singular_values[:rank].square() / max(float(old_rows.shape[0]), 1.0)
        new_projection = new_rows @ candidates
        new_energy = new_projection.square().mean(dim=0)
        scores = old_energy / (new_energy + float(eps))
        keep = min(int(k), int(scores.numel()))
        order = torch.argsort(scores, descending=True)[:keep]
        basis = candidates[:, order].contiguous()
        basis = _complete_basis(
            basis,
            dim=int(old_rows.shape[1]),
            k=k,
            seed=_stable_seed(seed, module_name),
            random_fill=random_fill,
        )
        if basis is None:
            continue
        p_in_by_module[module_name] = basis
        print(
            "Contrastive-Fisher input subspace: "
            f"module={module_name}, old_rows={old_rows.shape[0]}, "
            f"new_rows={new_rows.shape[0]}, candidate_k={rank}, "
            f"score_max={float(scores.max().item()):.4g}, "
            f"score_min_kept={float(scores[order[-1]].item()):.4g}, "
            f"final_k={basis.shape[1]}, random_fill={int(bool(random_fill))}"
        )
    return p_in_by_module
