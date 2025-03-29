import torch
import torch.nn as nn
from torch.nn import functional as F


def get_loss_module(config):

    task = config['task']

    if (task == "imputation") or (task == "transduction"):
        return MaskedMSELoss(reduction='none')  # outputs loss for each batch element

    if task == "classification":

        if config['focal_loss']:
             return CrossEntropyFocalLoss(alpha=config['focal_loss_alpha'],
                                         gamma=config['focal_loss_gamma'],
                                         reduction='none')  # outputs loss for each batch sample
        else:
            return NoFussCrossEntropyLoss(reduction='none')  # outputs loss for each batch sample

    if task == "regression":
        return nn.MSELoss(reduction='none')  # outputs loss for each batch sample

    else:
        raise ValueError("Loss module for task '{}' does not exist".format(task))


def l2_reg_loss(model):
    """Returns the squared L2 norm of output layer of given model"""

    for name, param in model.named_parameters():
        if name == 'output_layer.weight':
            # print(f"{name} -> {param.device}")
            return torch.sum(torch.square(param))


class NoFussCrossEntropyLoss(nn.CrossEntropyLoss):
    """
    pytorch's CrossEntropyLoss is fussy: 1) needs Long (int64) targets only, and 2) only 1D.
    This function satisfies these requirements
    """

    def forward(self, inp, target):
        return F.cross_entropy(inp, target.long().squeeze(), weight=self.weight,
                               ignore_index=self.ignore_index, reduction=self.reduction)

class CrossEntropyFocalLoss(nn.Module):
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.

    Ref: https://pytorch.org/vision/main/_modules/torchvision/ops/focal_loss.html

    Args:
        inputs (Tensor): A float tensor of arbitrary shape.
                The predictions for each example.
        targets (Tensor): A float tensor with the same shape as inputs. Stores the binary
                classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha (float): Weighting factor in range (0,1) to balance
                positive vs negative examples or -1 for ignore. Default: ``0.25``.
        gamma (float): Exponent of the modulating factor (1 - p_t) to
                balance easy vs hard examples. Default: ``2``.
        reduction (string): ``'none'`` | ``'mean'`` | ``'sum'``
                ``'none'``: No reduction will be applied to the output.
                ``'mean'``: The output will be averaged.
                ``'sum'``: The output will be summed. Default: ``'none'``.
    Returns:
        Loss tensor with the reduction option applied.
    """
    def __init__(self,
                 alpha: float = 0.25,
                 gamma: float = 2,
                 reduction: str = 'none') -> torch.Tensor:

        super(CrossEntropyFocalLoss, self).__init__()

        self.alpha = torch.tensor([alpha, 1-alpha])
        # self.gamma = gamma
        self.gamma = torch.tensor(gamma)
        self.reduction = reduction

        if torch.cuda.is_available():
            # print('cuda is available')
            # Get the GPU device
            device = torch.device('cuda')
            # Move the tensor to the GPU
            self.alpha = self.alpha.to(device)
            self.gamma = self.gamma.to(device)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # print(f'inputs.shape: {inputs.shape} inputs.dtype: {inputs.dtype}')
        # print(f'targets.shape: {targets.shape}')

        # print(f'inputs: {inputs}')
        # print(f'targets: {targets}')

        # targets = targets.type(torch.long)
        targets = torch.squeeze(targets)
        targets = targets.long()
        targets = F.one_hot(targets, num_classes=2)

        targets = targets.type(torch.float)

        if targets.shape != inputs.shape:
            targets = torch.unsqueeze(targets, 0)

        if torch.cuda.is_available():
            # print('cuda is available')
            # Get the GPU device
            device = torch.device('cuda')
            # Move the tensor to the GPU
            inputs = inputs.to(device)
            targets = targets.to(device)

        # print(f'targets.shape: {targets.shape} targets.dtype: {targets.dtype}')
        # print(f'targets: {targets}')

        # exit()

        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="sum")
        targets = targets.type(torch.long)
        at = self.alpha.gather(0, targets.data.view(-1))
        pt = torch.exp(-bce_loss)
        loss = at*(1-pt)**self.gamma * bce_loss
        # Check reduction option and return loss accordingly
        if self.reduction == "none":
            pass
        elif self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()
        else:
            raise ValueError(
                f"Invalid Value for arg 'reduction': '{self.reduction} \n Supported reduction modes: 'none', 'mean', 'sum'"
            )
        return loss


class MaskedMSELoss(nn.Module):
    """ Masked MSE Loss
    """

    def __init__(self, reduction: str = 'mean'):

        super().__init__()

        self.reduction = reduction
        self.mse_loss = nn.MSELoss(reduction=self.reduction)

    def forward(self,
                y_pred: torch.Tensor, y_true: torch.Tensor, mask: torch.BoolTensor) -> torch.Tensor:
        """Compute the loss between a target value and a prediction.

        Args:
            y_pred: Estimated values
            y_true: Target values
            mask: boolean tensor with 0s at places where values should be ignored and 1s where they should be considered

        Returns
        -------
        if reduction == 'none':
            (num_active,) Loss for each active batch element as a tensor with gradient attached.
        if reduction == 'mean':
            scalar mean loss over batch as a tensor with gradient attached.
        """

        # for this particular loss, one may also elementwise multiply y_pred and y_true with the inverted mask
        masked_pred = torch.masked_select(y_pred, mask)
        masked_true = torch.masked_select(y_true, mask)

        return self.mse_loss(masked_pred, masked_true)
