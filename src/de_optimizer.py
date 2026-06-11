import time
import numpy as np
import torch

from rbf_model import train_rbf_model, predict_rbf_model
from metrics import regression_metrics


def fitness_func(position, X_train, y_train, X_val, y_val, device="cpu"):
    center_size = int(torch.round(position).item())
    center_size = max(2, min(center_size, 50))

    model, _, _ = train_rbf_model(
        X_train, y_train, X_val, y_val,
        center_size=center_size,
        epochs=300,
        lr=0.01,
        device=device
    )

    y_val_pred = predict_rbf_model(model, X_val, device=device)
    rmse, _, _ = regression_metrics(y_val.ravel(), y_val_pred.ravel())

    return torch.tensor(rmse, dtype=torch.float32)


def run_de_experiment(X_train, y_train, X_val, y_val, X_test, y_test, y_scaler, device="cpu"):
    num_particles = 20
    F = 0.8
    CR = 0.9
    max_iter = 30

    positions = 2 + 48 * torch.rand(num_particles)
    init_positions = positions.clone()

    values = torch.zeros(num_particles)
    for i in range(num_particles):
        values[i] = fitness_func(positions[i], X_train, y_train, X_val, y_val, device=device)

    gbest_idx = torch.argmin(values)
    gbest = positions[gbest_idx].clone()
    gbest_val = values[gbest_idx].clone()

    gbest_history = [gbest_val.item()]

    start_time = time.time()

    for epoch in range(max_iter):
        new_positions = positions.clone()

        for i in range(num_particles):
            idxs = torch.randperm(num_particles)
            idxs = idxs[idxs != i]
            r1, r2, r3 = idxs[:3]

            v = positions[r1] + F * (positions[r2] - positions[r3])
            v = torch.clamp(v, 2, 50)

            if torch.rand(1).item() < CR:
                u = v
            else:
                u = positions[i]

            if fitness_func(u, X_train, y_train, X_val, y_val, device=device) < fitness_func(positions[i], X_train, y_train, X_val, y_val, device=device):
                new_positions[i] = u

        positions = new_positions

        values = torch.zeros(num_particles)
        for i in range(num_particles):
            values[i] = fitness_func(positions[i], X_train, y_train, X_val, y_val, device=device)

        min_idx = torch.argmin(values)
        if values[min_idx] < gbest_val:
            gbest = positions[min_idx].clone()
            gbest_val = values[min_idx].clone()

        gbest_history.append(gbest_val.item())

        if epoch % 5 == 0:
            print("[DE] Epoch:", epoch, "Best Val RMSE:", gbest_val.item())

    best_center_size = int(torch.round(gbest).item())

    X_train_final = np.vstack([X_train, X_val])
    y_train_final = np.vstack([y_train, y_val])

    final_model, train_loss_list, _ = train_rbf_model(
        X_train_final, y_train_final, X_val, y_val,
        center_size=best_center_size,
        epochs=500,
        lr=0.01,
        device=device
    )

    y_pred_scaled = predict_rbf_model(final_model, X_test, device=device)
    elapsed = time.time() - start_time

    y_true = y_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
    y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    rmse, mae, r2 = regression_metrics(y_true, y_pred)

    result = {
        "method": "DE-RBF",
        "best_num_centers": best_center_size,
        "val_RMSE": gbest_val.item(),
        "test_RMSE": rmse,
        "test_MAE": mae,
        "test_R2": r2,
        "Time": elapsed
    }

    return result, y_pred, gbest_history, init_positions, positions, train_loss_list
