import torch
from torch.utils.data import Dataset


class DailySetDataset(Dataset):
    def __init__(self, daily_sets, daily_labels):
        self.daily_sets = daily_sets
        self.daily_labels = daily_labels

    def __len__(self):
        return len(self.daily_labels)

    def __getitem__(self, idx):
        return self.daily_sets[idx], self.daily_labels[idx]


def collate_fn(batch):
    sets = [item[0] for item in batch]
    labels = torch.stack([item[1] for item in batch])

    max_len = max(len(x) for x in sets)

    X_pad, mask = [], []

    for X in sets:
        n, d = X.shape
        pad_len = max_len - n

        if pad_len > 0:
            X_p = torch.cat([X, torch.zeros(pad_len, d)], dim=0)
        else:
            X_p = X

        m = torch.cat([torch.ones(n), torch.zeros(pad_len)], dim=0)

        X_pad.append(X_p)
        mask.append(m)

    return torch.stack(X_pad), torch.stack(mask), labels


def build_daily_sets_from_df(df, time_col, feature_cols, label_col):
    daily_sets, daily_labels = [], []

    grouped = df.groupby(time_col)
    for day, g in grouped:
        X = torch.tensor(g[feature_cols].values, dtype=torch.float32)
        y = torch.tensor(g[label_col].sum(), dtype=torch.float32)
        daily_sets.append(X)
        daily_labels.append(y)

    return daily_sets, torch.stack(daily_labels)
