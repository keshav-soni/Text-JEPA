"""Reuse deterministic frozen-backbone outputs across overlapping training windows."""
import torch


class FrozenTokenCache:
    def __init__(self, pool, tokenizer, encoders, device):
        states = {}
        actions = {}
        state_windows = []
        action_windows = []
        for row in pool:
            histories = [row['h_0_text'], *row['target_histories']]
            state_windows.append([states.setdefault(text, len(states)) for text in histories])
            action_windows.append([actions.setdefault(text, len(actions)) for text in row['actions']])
        self.state_windows = torch.tensor(state_windows, device=device)
        self.action_windows = torch.tensor(action_windows, device=device)
        self.states = self.encode(list(states), 512, tokenizer, encoders, device)
        self.actions = self.encode(list(actions), 32, tokenizer, encoders, device)

    @staticmethod
    @torch.no_grad()
    def encode(texts, limit, tokenizer, encoders, device):
        encoders.backbone.eval()
        tokens = tokenizer(texts, truncation=True, max_length=limit)['input_ids']
        width = max(map(len, tokens))
        hidden = encoders.backbone.config.hidden_size
        features = torch.empty((len(texts), width, hidden), device=device)
        lengths = torch.tensor([len(row) for row in tokens], device=device)
        for start in range(0, len(tokens), 32):
            batch = tokenizer.pad({'input_ids': tokens[start:start+32]}, return_tensors='pt').to(device)
            values = encoders.extract_features(batch.input_ids, batch.attention_mask)
            features[start:start+len(values), :values.shape[1]] = values
        # Padding must be finite even when its attention weight is zero.
        positions = torch.arange(width, device=device)
        mask = positions < lengths[:, None]
        for start in range(0, len(tokens), 128):
            features[start:start+128].masked_fill_(~mask[start:start+128, :, None], 0)
        return features, mask

    def batch(self, indices):
        return {'cached_states': self.lookup(self.states, self.state_windows[indices]),
                'cached_actions': self.lookup(self.actions, self.action_windows[indices])}

    @staticmethod
    def lookup(table, indices):
        features, masks = table
        return [(features[idx], masks[idx]) for idx in indices.T]
