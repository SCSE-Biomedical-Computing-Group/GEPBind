# graphgps/loader/dataset/abag_dg.py
import os.path as osp
import torch
from torch_geometric.data import InMemoryDataset

class ABAGDGDataset(InMemoryDataset):
    """
    Loads prebuilt graphs from:
      datasets/ABAG-DG/processed/data.pt   # list[Data]
      datasets/ABAG-DG/split_dict.pt       # {'train','val','test'}
    """
    def __init__(self, root='datasets', transform=None, pre_transform=None):
        folder = osp.join(root, 'ABAG-DG')
        super().__init__(folder, transform, pre_transform)

        # data.pt was saved as a Python list[Data] by your builder
        data_list = torch.load(self.processed_paths[0])
        data, slices = self.collate(data_list)
        self.data, self.slices = data, slices

        split_path = osp.join(self.root, 'split_dict.pt')
        if osp.exists(split_path):
            s = torch.load(split_path)
            # GraphGPS expects a list [train_idx, val_idx, test_idx]
            self.split_idxs = [s['train'], s['val'], s['test']]

    @property
    def processed_file_names(self):
        # Resolves to: datasets/ABAG-DG/processed/data.pt
        return 'data.pt'

    def get_idx_split(self):
        split_path = osp.join(self.root, 'split_dict.pt')
        return torch.load(split_path)
