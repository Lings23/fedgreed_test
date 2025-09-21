import torch

from src.settings import settings


def flip_labels(labels: torch.tensor, total_number_classes: int) -> torch.tensor:
    """
    反转攻击
    Flips the given labels across the range of classes.
    For a label `y` in a classification task with `C` classes, the flipped label becomes `C - 1 - y`.
    C是类别数.y翻转后的标签变为 C - 1 - y
    :param labels: Tensor of class labels to be flipped.需要被翻转的类型标签张量
    :param total_number_classes: Total number of classes in the classification task.总类别数
    :return: A tensor of flipped class labels.翻转后的标签张量
    """
    flipped_tensor = total_number_classes - 1 - labels
    return flipped_tensor


def add_gaussian_noise(parameters):
    """
    高斯噪声攻击
    Adds Gaussian noise with user-defined mean and standard deviation to model parameters
    :param parameters: Model parameters模型参数
    """
    for param in parameters:
        if param.grad is not None:#梯度不为空
            noise = torch.randn_like(param.grad) * settings.attack.std + settings.attack.mean#高斯噪声生成
            param.grad += noise


def flip_sign(parameters):
    """
    翻转符号攻击
    Flips sign of gradient for model parameters.
    :param parameters: Model parameters
    """
    for param in parameters:
        if param.grad is not None:
            param.grad *= -1  # Flip the sign of the gradients翻转梯度方向
