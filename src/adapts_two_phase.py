"""AdaPTS 风格的两阶段训练。

Phase 1: 训练预测头（one-cycle scheduler）
Phase 2: 冻结预测头，训练适配器（reduce-on-plateau）
"""
import torch
import torch.nn as nn
from src.adapts_train import evaluate
from src.moment_adapter import MomentAdapterModel

def train_phase1(model, train_loader, val_loader, device, epochs=10, lr=1e-3):
    """Phase 1: 训练预测头，适配器随机初始化。"""
    print(f"\n=== Phase 1: Training head ({epochs} epochs) ===")
    
    # 冻结 backbone 和 adapter，只训练 head
    for name, param in model.named_parameters():
        if 'head' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
    
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable_params):,}")
    
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader)
    )
    
    best_val_mse = float('inf')
    best_head_state = None
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        
        for batch in train_loader:
            context = batch['context'].to(device)
            target = batch['target'].to(device)
            
            optimizer.zero_grad()
            pred = model(context)
            loss = nn.MSELoss()(pred, target)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        avg_loss = total_loss / n_batches
        val_mse, val_mae = evaluate(model, val_loader, device)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}, val_mse={val_mse:.4f}, val_mae={val_mae:.4f}, lr={current_lr:.6f}")
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_head_state = {k: v.clone() for k, v in model.backbone.head.state_dict().items()}
    
    # 恢复最佳 head
    model.backbone.head.load_state_dict(best_head_state)
    print(f"Phase 1 complete. Best val_mse: {best_val_mse:.4f}")
    
    return best_val_mse

def train_phase2(model, train_loader, val_loader, device, epochs=30, lr=1e-3, patience=5):
    """Phase 2: 冻结预测头，训练适配器。"""
    print(f"\n=== Phase 2: Training adapter ({epochs} epochs) ===")
    
    # 冻结 backbone 和 head，只训练 adapter
    for name, param in model.named_parameters():
        if 'adapter' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
    
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"Trainable params: {n_trainable:,}")
    
    # 如果没有可训练参数，直接返回
    if n_trainable == 0:
        print("No trainable parameters in adapter, skipping Phase 2")
        val_mse, val_mae = evaluate(model, val_loader, device)
        return val_mse
    
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    best_val_mse = float('inf')
    best_adapter_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        
        for batch in train_loader:
            context = batch['context'].to(device)
            target = batch['target'].to(device)
            
            optimizer.zero_grad()
            pred = model(context)
            loss = nn.MSELoss()(pred, target)
            
            # HyC 额外的 hyperbolic loss
            if hasattr(model.adapter, 'hyperbolic_loss'):
                loss = loss + 0.1 * model.adapter.hyperbolic_loss()
            
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        avg_loss = total_loss / n_batches
        val_mse, val_mae = evaluate(model, val_loader, device)
        scheduler.step(val_mse)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}, val_mse={val_mse:.4f}, val_mae={val_mae:.4f}, lr={current_lr:.6f}")
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_adapter_state = {k: v.clone() for k, v in model.adapter.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        if current_lr < 1e-6:
            print(f"Learning rate too small ({current_lr:.2e}), stopping")
            break
    
    # 恢复最佳 adapter
    if best_adapter_state is not None:
        model.adapter.load_state_dict(best_adapter_state)
    print(f"Phase 2 complete. Best val_mse: {best_val_mse:.4f}")
    
    return best_val_mse

def train_adapts_style(model, train_loader, val_loader, test_loader, device, 
                       phase1_epochs=10, phase2_epochs=30, lr=1e-3):
    """AdaPTS 风格的两阶段训练。"""
    print("\n" + "="*60)
    print("AdaPTS-style Two-Phase Training")
    print("="*60)
    
    # Phase 1: 训练预测头
    phase1_val_mse = train_phase1(
        model, train_loader, val_loader, device,
        epochs=phase1_epochs, lr=lr
    )
    
    # Phase 2: 训练适配器
    phase2_val_mse = train_phase2(
        model, train_loader, val_loader, device,
        epochs=phase2_epochs, lr=lr, patience=5
    )
    
    # 最终评估
    print("\n=== Final Evaluation ===")
    test_mse, test_mae = evaluate(model, test_loader, device)
    print(f"Test MSE: {test_mse:.4f}, Test MAE: {test_mae:.4f}")
    
    return {
        'phase1_val_mse': phase1_val_mse,
        'phase2_val_mse': phase2_val_mse,
        'test_mse': test_mse,
        'test_mae': test_mae
    }
