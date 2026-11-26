# Autora: Giulia Katherine Romas Tomazeli

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


class CachedFeatureDataset(Dataset):
    """
    Cache em memória de características espaciais dos backbones 
    ConvNeXt-Swin congelados para busca de arquiteturas.
    """
    
    def __init__(self, convnext_features, swin_features, labels, fids):
        self.convnext_features = convnext_features
        self.swin_features = swin_features
        self.labels = labels
        self.fids = list(fids)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {"convnext_features": self.convnext_features[index],
                "swin_features": self.swin_features[index],
                "label": self.labels[index], "fid": self.fids[index]}


@torch.inference_mode()
def cache_frozen_backbone_features(dataset, model, batch_size, device, num_workers=0):
    """
    Calcula os mapas de características determinísticos uma única vez.
    O dataset de entrada deve estar sem aumento de dados (data augmentation).
    """

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    
    convnext_batches, swin_batches, labels, fids = [], [], [], []
    
    model.eval()
    
    for batch in tqdm(loader, desc="Cache de features", leave=False):
        convnext_map, swin_map = model.extract_backbone_features(batch["image"].to(device))
        
        convnext_batches.append(convnext_map.cpu().contiguous())
        swin_batches.append(swin_map.cpu().contiguous())
        
        labels.append(batch["label"].cpu())
        fids.extend(batch["fid"])

    return CachedFeatureDataset(torch.cat(convnext_batches), torch.cat(swin_batches), torch.cat(labels).long(), fids)
