from transformers import Trainer


class MemorySubspaceTrainer(Trainer):
    """Trainer for SFT plus optional protected-subspace LoRA regularization."""

    def __init__(
        self,
        *args,
        clora_regularizer=None,
        orth_lambda=0.0,
        regularizer_start_ratio=0.0,
        regularizer_ramp_ratio=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.clora_regularizer = clora_regularizer
        self.orth_lambda = float(orth_lambda)
        self.regularizer_start_ratio = float(regularizer_start_ratio)
        self.regularizer_ramp_ratio = float(regularizer_ramp_ratio)
        self._last_regularizer_log_step = None

    def _training_progress(self):
        max_steps = getattr(self.state, "max_steps", 0) or self.args.max_steps
        if max_steps is None or max_steps <= 0:
            return 1.0
        progress = float(self.state.global_step) / float(max_steps)
        return min(max(progress, 0.0), 1.0)

    def _regularizer_scale(self):
        start = min(max(self.regularizer_start_ratio, 0.0), 1.0)
        ramp = max(self.regularizer_ramp_ratio, 0.0)
        progress = self._training_progress()
        if progress < start:
            return 0.0
        if ramp <= 0:
            return 1.0
        return min(max((progress - start) / ramp, 0.0), 1.0)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss
        ce_value = loss.detach().float()
        regularizer_scale = self._regularizer_scale()
        log_payload = {}

        if (
            regularizer_scale > 0
            and self.orth_lambda > 0
            and self.clora_regularizer is not None
        ):
            orth_loss = self.clora_regularizer.loss(model)
            if orth_loss is not None:
                effective_lambda = self.orth_lambda * regularizer_scale
                orth_scaled = effective_lambda * orth_loss
                loss = loss + orth_scaled
                log_payload.update(
                    {
                        "ce_loss": ce_value.item(),
                        "orth_loss": orth_loss.detach().float().item(),
                        "orth_lambda_effective": effective_lambda,
                        "orth_scaled": orth_scaled.detach().float().item(),
                        "orth_ratio": (
                            orth_scaled.detach().float() / ce_value.clamp_min(1e-8)
                        ).item(),
                        "regularizer_scale": regularizer_scale,
                    }
                )

        if (
            log_payload
            and self.state.global_step != self._last_regularizer_log_step
            and self.state.global_step % self.args.logging_steps == 0
        ):
            self._last_regularizer_log_step = self.state.global_step
            log_payload["total_loss"] = loss.detach().float().item()
            self.log(log_payload)

        return (loss, outputs) if return_outputs else loss

