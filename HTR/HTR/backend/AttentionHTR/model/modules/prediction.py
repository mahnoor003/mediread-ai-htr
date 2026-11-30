import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Attention(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(Attention, self).__init__()
        self.attention_cell = AttentionCell(input_size, hidden_size, num_classes)
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.generator = nn.Linear(hidden_size, num_classes)

    def _char_to_onehot(self, input_char, onehot_dim=None):
        if onehot_dim is None:
            onehot_dim = self.num_classes
        input_char = input_char.unsqueeze(1)  # [B, 1]
        batch_size = input_char.size(0)
        one_hot = torch.zeros(batch_size, onehot_dim, device=device)
        one_hot.scatter_(1, input_char, 1)
        return one_hot

    def forward(self, batch_H, text, is_train=True, batch_max_length=25):
        """
        batch_H: encoder features [B, H, C] or [B, T, C]
        text: [B, T] text indices (including [GO] token at index 0)
        is_train: training or inference
        batch_max_length: maximum decoding length
        """

        batch_size = batch_H.size(0)
        seq_len = text.size(1) if is_train else batch_max_length + 1

        # initialize outputs
        output_hiddens = torch.zeros(batch_size, seq_len, self.hidden_size, device=device)
        hidden = (
            torch.zeros(batch_size, self.hidden_size, device=device),
            torch.zeros(batch_size, self.hidden_size, device=device)
        )

        if is_train:
            for i in range(seq_len):
                # convert current input char index to one-hot
                char_onehots = self._char_to_onehot(text[:, i])
                hidden, alpha = self.attention_cell(hidden, batch_H, char_onehots)
                output_hiddens[:, i, :] = hidden[0]
            probs = self.generator(output_hiddens)

        else:
            # inference / auto-regressive
            targets = torch.zeros(batch_size, dtype=torch.long, device=device)  # start with [GO]
            probs = torch.zeros(batch_size, seq_len, self.num_classes, device=device)

            for i in range(seq_len):
                char_onehots = self._char_to_onehot(targets)
                hidden, alpha = self.attention_cell(hidden, batch_H, char_onehots)
                probs_step = self.generator(hidden[0])
                probs[:, i, :] = probs_step
                _, next_input = probs_step.max(1)
                targets = next_input

        return probs


class AttentionCell(nn.Module):
    def __init__(self, input_size, hidden_size, num_embeddings):
        super(AttentionCell, self).__init__()
        self.i2h = nn.Linear(input_size, hidden_size, bias=False)
        self.h2h = nn.Linear(hidden_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)
        self.rnn = nn.LSTMCell(input_size + num_embeddings, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, prev_hidden, batch_H, char_onehots):
        """
        prev_hidden: tuple (h, c) each [B, H]
        batch_H: encoder output [B, T, C]
        char_onehots: one-hot of previous char [B, num_classes]
        """

        # compute attention
        batch_H_proj = self.i2h(batch_H)  # [B, T, H]
        prev_hidden_proj = self.h2h(prev_hidden[0]).unsqueeze(1)  # [B, 1, H]

        e = self.score(torch.tanh(batch_H_proj + prev_hidden_proj))  # [B, T, 1]
        alpha = F.softmax(e, dim=1)  # attention weights [B, T, 1]

        context = torch.bmm(alpha.permute(0, 2, 1), batch_H).squeeze(1)  # [B, C]

        # concatenate context with previous char embedding
        concat_context = torch.cat([context, char_onehots], dim=1)  # [B, C + num_embeddings]

        # pass through LSTMCell
        cur_hidden = self.rnn(concat_context, prev_hidden)  # tuple (h, c)
        return cur_hidden, alpha
