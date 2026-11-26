# Autora: Giulia Katherine Romas Tomazeli

def forward_batch(model, batch, device):
    """
        Direciona a inferência do modelo para batches de imagens 
        ou mapas de características pré-computados dos backbones.
    """
    
    if "convnext_features" in batch:
        convnext_features = (batch["convnext_features"].to(device, non_blocking=True)
                             if model.branch_mode in {"convnext", "hybrid"} else None)
        
        swin_features = (batch["swin_features"].to(device, non_blocking=True)
                         if model.branch_mode in {"swin", "hybrid"} else None)
        
        return model.forward_from_features(convnext_features, swin_features)
    
    return model(batch["image"].to(device, non_blocking=True))
