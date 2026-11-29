"""Reuse deterministic frozen-backbone outputs across overlapping training windows."""
import torch

from models.encoders import MaskedMeanPooling


class FrozenTokenCache:
    def __init__(self, pool, tokenizer, encoders, device, context=512, pool_observations=False):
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
        self.pool_observations = pool_observations
        self.packed = (not pool_observations) and context > 512
        if pool_observations:
            # Masked-mean obs head is parameter-free: store [N, H] once.
            self.states = self.encode_pooled(list(states), context, tokenizer, encoders, device)
        elif self.packed:
            self.states = self.encode_packed(list(states), context, tokenizer, encoders, device)
        else:
            self.states = self.encode(list(states), context, tokenizer, encoders, device)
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

    @staticmethod
    @torch.no_grad()
    def encode_pooled(texts, limit, tokenizer, encoders, device):
        """Encode then masked-mean once; keep only the [N, H] state vectors."""
        encoders.backbone.eval()
        pooler = MaskedMeanPooling()
        tokens = tokenizer(texts, truncation=True, max_length=limit)['input_ids']
        sizes = [len(ids) for ids in tokens]
        hidden_size = encoders.backbone.config.hidden_size
        pooled = torch.empty((len(texts), hidden_size), device=device)
        start = 0
        while start < len(tokens):
            width = max(sizes[start:start + 32])
            count = max(1, min(32, 32 * 768 ** 2 // max(width, 1) ** 2))
            ids = tokens[start:start + count]
            batch = tokenizer.pad({'input_ids': ids}, return_tensors='pt').to(device)
            values = encoders.extract_features(batch.input_ids, batch.attention_mask)
            pooled[start:start + len(ids)] = pooler(values, batch.attention_mask)
            start += len(ids)
        return pooled

    @staticmethod
    @torch.no_grad()
    def encode_packed(texts, limit, tokenizer, encoders, device):
        """Store actual tokens contiguously so one long history cannot pad the entire corpus."""
        encoders.backbone.eval()
        tokens = tokenizer(texts, truncation=True, max_length=limit)['input_ids']
        sizes = [len(ids) for ids in tokens]
        lengths = torch.tensor(sizes, device=device)
        offsets = lengths.cumsum(0) - lengths
        hidden_size = encoders.backbone.config.hidden_size
        if sum(sizes) * hidden_size * 4 + 8 * 2**30 > torch.cuda.mem_get_info(device)[0]:
            return None
        features = torch.empty((sum(sizes), hidden_size), device=device)
        start = offset = 0
        while start < len(tokens):
            width = max(sizes[start:start+32])
            count = max(1, min(32, 32 * 768**2 // width**2))
            ids = tokens[start:start+count]
            batch = tokenizer.pad({'input_ids': ids}, return_tensors='pt').to(device)
            values = encoders.extract_features(batch.input_ids, batch.attention_mask)
            n = sum(sizes[start:start+count])
            features[offset:offset+n] = values[batch.attention_mask.bool()]
            start += len(ids)
            offset += n
        return features, offsets, lengths

    @staticmethod
    def lookup_packed(table, indices):
        features, offsets, lengths = table
        result = []
        for column in indices.T:
            sizes = lengths[column]
            pos = torch.arange(sizes.max().item(), device=features.device)
            mask = pos[None, :] < sizes[:, None]
            idx = offsets[column, None] + pos.masked_fill(~mask, 0)
            result.append((features[idx], mask))
        return result

    def batch(self, indices):
        if self.pool_observations:
            windows = self.state_windows[indices]
            pooled_states = [self.states[windows[:, column]] for column in range(windows.shape[1])]
            return {'pooled_states': pooled_states,
                    'cached_actions': self.lookup(self.actions, self.action_windows[indices])}
        lookup = self.lookup_packed if self.packed else self.lookup
        return {'cached_states': lookup(self.states, self.state_windows[indices]),
                'cached_actions': self.lookup(self.actions, self.action_windows[indices])}

    @staticmethod
    def lookup(table, indices):
        features, masks = table
        return [(features[idx], masks[idx]) for idx in indices.T]
