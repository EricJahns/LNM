import torch

def TET_loss(outputs, labels, criterion, lamb = 1e-3):
    T = outputs.size(0)
    Loss_es = 0
    for t in range(T):
        Loss_es += criterion(outputs[t], labels)
    Loss_es = Loss_es / T # L_TET
    if lamb != 0:
        MMDLoss = torch.nn.MSELoss()
        y = torch.zeros_like(outputs).fill_(1.0)
        Loss_mmd = MMDLoss(outputs, y) # L_mse
    else:
        Loss_mmd = 0
    return (1 - lamb) * Loss_es + lamb * Loss_mmd # L_Total

def mixup_criterion(criterion, pred, y_a, y_b, lam, smoothing, num_classes, enabled=True):
    # Convert y_a and y_b to one-hot
    y_a_oh = torch.nn.functional.one_hot(y_a, num_classes).float()
    y_b_oh = torch.nn.functional.one_hot(y_b, num_classes).float()

    # Mix the one-hot labels
    mixed = lam * y_a_oh + (1 - lam) * y_b_oh

    # Apply label smoothing
    if smoothing > 0:
        mixed = mixed * (1 - smoothing) + smoothing / num_classes

    # Compute loss
    return criterion(pred, mixed)
