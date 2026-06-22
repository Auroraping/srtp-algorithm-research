"""
=======================================================================
  Trainer for DeepSets-Newsvendor (with τ-loss)
  Features:
    - mini-batch training loop
    - validation after each epoch
    - early stopping based on validation loss
    - automatic saving and reloading of the best model
    - tqdm progress bars for readability

  Notes:
    - We pass (X_pad, mask, y) from DataLoader
    - Loss is computed with a NewsvendorLoss(tau)
    - save_path 是单模型的存储路径
=======================================================================
"""

import torch
import random
import numpy as np
from tqdm import tqdm


def trainer(model, criterion, optimizer,
            train_loader, val_loader,
            epochs, device, patience,
            save_path,
            save_optimizer: bool = False,
            seed: int | None = None,
            log_file: str | None = None):
    """
    Parameters:
        model        : PyTorch model
        criterion    : loss function (NewsvendorLoss with τ)
        optimizer    : optimizer (Adam etc.)
        train_loader : DataLoader
        val_loader   : DataLoader
        epochs       : max training epochs
        device       : 'cuda' or 'cpu'
        patience     : early stopping patience
        save_path    : where to save the best model
        save_optimizer : whether to save optimizer.state_dict()
        seed           : random seed for reproducibility
        log_file       : optional log file path

    Behavior:
        - The best validation-loss model is saved to save_path
        - After training completes (or early stopping), the best model
          is automatically loaded back into memory.
        - 返回 best_val_loss
    """

    # ------------------- 日志函数 -------------------
    def log(msg: str):
        print(msg)
        if log_file is not None:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(str(msg) + "\n")

    # ------------------- 随机种子 -------------------
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    best_val_loss = float('inf')  # 最优验证损失
    no_improve_epochs = 0         # early stopping counter

    model.to(device)

    log("\n================= Training Start =================")
    log(f"Saving best model to: {save_path}\n")
    if log_file is not None:
        log(f"Logging to: {log_file}")

    # ======================================================
    #                    Epoch Loop
    # ======================================================
    for epoch in range(1, epochs + 1):

        # --------------------------------------------------
        #                Training Phase
        # --------------------------------------------------
        model.train()
        total_train_loss = 0.0
        total_train_samples = 0

        train_bar = tqdm(train_loader, desc=f"[Train Epoch {epoch}]")

        for X_pad, mask, y in train_bar:
            X_pad = X_pad.to(device)
            mask  = mask.to(device)
            y     = y.to(device)

            optimizer.zero_grad()

            y_pred = model(X_pad, mask)
            loss = criterion(y_pred, y)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * y.size(0)
            total_train_samples += y.size(0)

        avg_train_loss = total_train_loss / max(total_train_samples, 1)

        # --------------------------------------------------
        #                Validation Phase
        # --------------------------------------------------
        model.eval()
        total_val_loss = 0.0
        total_val_samples = 0

        val_bar = tqdm(val_loader, desc=f"[Val   Epoch {epoch}]", leave=False)

        with torch.no_grad():
            for X_pad, mask, y in val_bar:
                X_pad = X_pad.to(device)
                mask  = mask.to(device)
                y     = y.to(device)

                y_pred = model(X_pad, mask)
                loss = criterion(y_pred, y)

                total_val_loss += loss.item() * y.size(0)
                total_val_samples += y.size(0)

        avg_val_loss = total_val_loss / max(total_val_samples, 1)

        log(f"Epoch {epoch:03d} | "
            f"Train Loss = {avg_train_loss:.4f} | "
            f"Val Loss = {avg_val_loss:.4f}")

        # --------------------------------------------------
        #                Early Stopping Logic
        # --------------------------------------------------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve_epochs = 0

            # 保存最优模型
            if save_optimizer:
                state = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                }
                torch.save(state, save_path)
            else:
                torch.save(model.state_dict(), save_path)

            log(f">>> New Best Model Saved!  (Val={best_val_loss:.4f})")

        else:
            no_improve_epochs += 1
            log(f">>> No improvement [{no_improve_epochs}/{patience}]")

            if no_improve_epochs >= patience:
                log("\n>>> Early Stopping Triggered!")
                break

    # ------------------------------------------------------
    # Load best model after training finishes
    # ------------------------------------------------------
    log(f"\n>>> Loading Best Model from {save_path} ...")
    state = torch.load(save_path, map_location=device)

    # 兼容两种保存格式：只存 model 或存 dict(model+optimizer)
    if isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(state)

    log(">>> Best Model Loaded Successfully!")
    log("================= Training Finished =================\n")

    return best_val_loss
