import numpy as np
import torch as th
from torch import nn
from torch.nn.modules.loss import _Loss
from torch.nn import functional as F
from scipy.interpolate import PchipInterpolator
from statsmodels.stats.stattools import medcouple

from denseweight import DenseWeight


class BMCLoss(_Loss):
    def __init__(self, device, init_noise_sigma=8.):
        super(BMCLoss, self).__init__()
        self.device = device
        self.noise_sigma = th.nn.Parameter(th.tensor(init_noise_sigma, requires_grad=True, device=device))

    def forward(self, predict, target):
        if len(predict.shape) == 1:
            predict = predict.unsqueeze(1)
        if len(target.shape) == 1:
            target = target.unsqueeze(1)
        noise_var = self.noise_sigma ** 2
        return self.bmc_loss(predict, target, noise_var)

    def bmc_loss(self, predict, target, noise_var):
        logit_s = - (predict - target.T).pow(2) / (2 * noise_var)
        loss = F.cross_entropy(logit_s, th.arange(predict.shape[0], device=self.device))
        loss = loss * (2 * noise_var)
        return loss


class DensityWeightMSELoss(_Loss):
    def __init__(self, all_targets_of_train_set: np.ndarray, alpha: float = 1.0):
        super(DensityWeightMSELoss, self).__init__()
        self.weight_model = DenseWeight(alpha=alpha)
        self.weight_model.fit(all_targets_of_train_set)

    def forward(self, predicts, targets):
        weights = th.from_numpy(self.weight_model(targets.numpy(force=True)))
        weights = weights.to(device=predicts.device, dtype=predicts.dtype)
        squared_diff = th.pow(predicts - targets, 2)
        weighted_loss = th.mean(weights * squared_diff)
        return weighted_loss


class SERALoss(nn.Module):
    def __init__(self, all_targets_of_train_set: np.ndarray, extr_type="both", balance_method="none", alpha=None):
        super(SERALoss, self).__init__()
        if extr_type not in ["both", "high", "low"]:
            raise KeyError('extr_type参数必须为"both", "high", "low"三者之一')
        else:
            self.extr_type = extr_type

        if alpha is not None:
            self.balance_method = "mixed"
            self.alpha = np.clip(alpha, 0, 1)
        else:
            self.balance_method = balance_method
            self.alpha = 1

        y = all_targets_of_train_set.flatten()
        control_x, control_y = self.get_phi_control_points(y, self.extr_type)
        self.phi_interpolator = PchipInterpolator(control_x, control_y, extrapolate=True)


    @staticmethod
    def get_adjusted_boxplot_stats(y: np.ndarray):
        q1, median, q3 = np.percentile(y, [25, 50, 75])
        iqr = q3 - q1
        mc_val = medcouple(y) if iqr != 0 else 0

        if mc_val >= 0:
            lower_fence = q1 - 1.5 * np.exp(-4 * mc_val) * iqr
            upper_fence = q3 + 1.5 * np.exp(3 * mc_val) * iqr
        else:
            lower_fence = q1 - 1.5 * np.exp(-3 * mc_val) * iqr
            upper_fence = q3 + 1.5 * np.exp(4 * mc_val) * iqr

        return {
            "median": median,
            "lower_fence": lower_fence,
            "upper_fence": upper_fence,
        }

    def get_phi_control_points(self, y: np.ndarray, extr_type: str):
        stats = self.get_adjusted_boxplot_stats(y)
        data_min, data_max = np.min(y), np.max(y)
        control_points = list()

        if extr_type in ["both", "low"]:
            control_points.append((stats["lower_fence"], 1.0))
        else:
            control_points.append((data_min, 0.0))

        control_points.append((stats["median"], 0.0))
        if extr_type in ["both", "high"]:
            control_points.append((stats["upper_fence"], 1.0))
        else:
            control_points.append((data_max, 0.0))

        control_points.sort(key=lambda x: x[0])
        unique_points = dict()
        for x, y_val in control_points:
            unique_points[x] = y_val
        sorted_unique_points = sorted(unique_points.items())

        control_x = np.array([p[0] for p in sorted_unique_points])
        control_y = np.array([p[1] for p in sorted_unique_points])
        return control_x, control_y

    def balance_weights(self, phi_values):
        if self.balance_method == "none":
            pass
        elif self.balance_method == "linear":

            base_weight = 0.5
            phi_values = base_weight + (1 - base_weight) * phi_values
        elif self.balance_method == "sqrt":
            phi_values = np.sqrt(phi_values)
        elif self.balance_method == "both":
            base_weight = 0.1
            phi_values = base_weight + (1 - base_weight) * phi_values
            phi_values = np.sqrt(phi_values)
        elif self.balance_method == "mixed":
            phi_values = 1 - self.alpha + self.alpha * phi_values
        else:
            raise KeyError("传入了未知的权重平衡方法")
        return phi_values

    def forward(self, predicts: th.Tensor, targets: th.Tensor) -> th.Tensor:
        predicts = predicts.flatten()
        targets = targets.flatten()
        targets_np = targets.numpy(force=True)

        phi_values = np.clip(self.phi_interpolator(targets_np), 0.0, 1.0)
        phi_values = self.balance_weights(phi_values)
        weights = th.from_numpy(phi_values).to(device=predicts.device, dtype=predicts.dtype)

        squared_diff = th.pow(predicts - targets, 2)
        weighted_loss = th.mean(weights * squared_diff)
        return weighted_loss
