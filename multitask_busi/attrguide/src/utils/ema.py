"""
Exponential Moving Average (EMA) of model parameters.

EMA maintains a smoothed copy of the model weights that often generalizes
better than the final training weights. Use the EMA model for validation
and testing to better match paper-reported metrics (e.g. Table 8/9).
"""
import copy
import logging
import torch
import torch.nn as nn


class ModelEMA:
    """
    Exponential Moving Average of model parameters.
    For parameters: shadow = decay * shadow + (1 - decay) * param
    For buffers (e.g. BatchNorm running_mean/var, num_batches_tracked): copy latest, do not EMA.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        """
        :param model: model to track
        :param decay: EMA decay (typically 0.999 or 0.9999)
        """
        self.decay = decay
        self.shadow = {}
        self._param_names = {n for n, _ in model.named_parameters()}
        self._init_from_model(model)

    def _init_from_model(self, model: nn.Module):
        state = model.state_dict()
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                self.shadow[k] = v.detach().clone()
            else:
                self.shadow[k] = copy.deepcopy(v)

    def update(self, model: nn.Module):
        """Update EMA from current model (call after optimizer.step()). Parameters: EMA; buffers: copy latest."""
        state = model.state_dict()
        for k in self.shadow:
            if k not in state:
                continue
            if not isinstance(state[k], torch.Tensor):
                continue
            if k in self._param_names:
                self.shadow[k].mul_(self.decay).add_(state[k].data, alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(state[k].data)

    def apply_to(self, model: nn.Module):
        """Temporarily replace model parameters with EMA weights (e.g. for validation)."""
        sd = self.state_dict()
        # move to model device so load_state_dict does not change model device
        model_device = next(model.parameters(), None)
        model_device = model_device.device if model_device is not None else torch.device('cpu')
        sd = {k: v.to(model_device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in sd.items()}
        model.load_state_dict(sd, strict=True)

    def state_dict(self):
        """Return EMA state dict (for saving checkpoint)."""
        return {k: v.cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v) for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict: dict):
        """Load EMA from a saved state dict."""
        self.shadow = {k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
                       for k, v in state_dict.items()}
