
import math
import torch
import torch.nn.functional as F

class FakeLinearOp(torch.autograd.Function):
    @staticmethod
    def symbolic(g, input, in_features, out_features, has_bias, name):
        # These become the operator attributes.
        kwargs = {
            "in_features_i": in_features,
            "out_features_i": out_features,
            "has_bias_i": has_bias,
            "name_s": name
        }
        from torch.onnx.symbolic_helper import _get_tensor_sizes
        out_sizes = _get_tensor_sizes(input)[:-1] + [out_features]
        output_type = input.type().with_sizes(out_sizes)
        return g.op("LlmExporter::FakeLinear", input, **kwargs).setType(output_type)

    @staticmethod
    def forward(ctx, input, in_features, out_features, has_bias, name):
        out_shape = list(input.shape)[:-1] + [out_features]
        return input.new_zeros(out_shape)

class FakeLinear(torch.nn.Module):
    def __init__(self, in_features, out_features, has_bias, name):
        super(FakeLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = has_bias
        self.name = name

    def forward(self, x):
        return FakeLinearOp.apply(x, self.in_features, self.out_features, self.has_bias, self.name)

class HyperConnectionOp(torch.autograd.Function):
    @staticmethod
    def symbolic(g, input, auxiliary, injection, phase, streams, hidden_size, rank, epsilon, has_inject, name):
        from torch.onnx.symbolic_helper import _get_tensor_sizes
        kwargs = {
            'phase_i': phase,
            'streams_i': streams,
            'hidden_size_i': hidden_size,
            'rank_i': rank,
            'epsilon_f': epsilon,
            'has_inject_i': int(has_inject),
            'name_s': name,
        }
        inputs = [input]
        if phase != 1:
            inputs.append(auxiliary)
        if phase == 3:
            inputs.append(injection)
        if phase == 1:
            shape = _get_tensor_sizes(input)[:-1]
            output_type = input.type().with_sizes(shape + [rank])
            if has_inject:
                act, inject = g.op('LlmExporter::HyperConnection', *inputs, **kwargs, outputs=2)
                act.setType(output_type)
                inject.setType(input.type().with_sizes(shape + [streams]))
                return act, inject
        elif phase == 2:
            output_type = input.type().with_sizes(_get_tensor_sizes(input)[:-1] + [hidden_size])
        else:
            output_type = input.type()
        return g.op('LlmExporter::HyperConnection', *inputs, **kwargs).setType(output_type)

    @staticmethod
    def forward(ctx, input, auxiliary, injection, phase, streams, hidden_size, rank, epsilon, has_inject, name):
        if phase == 0:
            grouped = input.reshape(*input.shape[:-1], streams, hidden_size).float()
            grouped = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + epsilon)
            return (grouped.flatten(-2) * auxiliary).to(input.dtype)
        if phase == 1:
            act = F.silu(input[..., :rank] / streams)
            if has_inject:
                return act, 2 * torch.sigmoid(input[..., rank:] / streams)
            return act
        if phase == 2:
            shape = (*input.shape[:-1], streams, hidden_size)
            return (torch.sigmoid(auxiliary).reshape(shape) * input.reshape(shape)).mean(dim=-2)
        if phase == 3:
            return input + (auxiliary.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)
        raise ValueError(f'Invalid HyperConnection phase: {phase}')


class FusedAttentionOp(torch.autograd.Function):
    @staticmethod
    def symbolic(g, query, key, value, attention_mask, output_dim, kv_cache, name, layer_index,
                 kv_shared_layer_index, head_dim, sparse_indices, attention_sink):
        # These become the operator attributes.
        kwargs = {
            "output_dim_i": output_dim,
            "kv_cache_i": kv_cache,
            "name_s": name,
            "layer_index_i": layer_index,
            "kv_shared_layer_index_i": kv_shared_layer_index,
            "head_dim_i": head_dim,
        }
        from torch.onnx.symbolic_helper import _get_tensor_sizes
        out_sizes = _get_tensor_sizes(query)[:2] + [output_dim]
        output_type = query.type().with_sizes(out_sizes)
        inputs = [query, key, value, attention_mask]
        from torch.onnx.symbolic_helper import _is_none
        kwargs["has_token_indices_i"] = int(not _is_none(sparse_indices))
        if not _is_none(sparse_indices):
            inputs.append(sparse_indices)
        if not _is_none(attention_sink):
            inputs.append(attention_sink)
        return g.op("LlmExporter::FusedAttention", *inputs, **kwargs).setType(output_type)

    @staticmethod
    def forward(ctx, query, key, value, attention_mask, output_dim, kv_cache, name, layer_index,
                kv_shared_layer_index, head_dim, sparse_indices, attention_sink):
        out_shape = list(query.shape)[:2] + [output_dim]
        return query.new_zeros(out_shape)

class FusedAttention(torch.nn.Module):
    def __init__(self, hidden_size, kv_cache, name, layer_index=-1, kv_shared_layer_index=-1,
                 head_dim=0):
        super(FusedAttention, self).__init__()
        self.hidden_size = hidden_size
        self.kv_cache = int(kv_cache)
        self.name = name
        self.layer_index = layer_index
        self.kv_shared_layer_index = kv_shared_layer_index
        self.head_dim = int(head_dim)

    def forward(self, query, key, value, attention_mask, attention_sink=None, sparse_indices=None):
        return FusedAttentionOp.apply(
            query, key, value, attention_mask, self.hidden_size, self.kv_cache, self.name,
            self.layer_index, self.kv_shared_layer_index, self.head_dim, sparse_indices, attention_sink)

class FusedSparseAttentionIndexerOp(torch.autograd.Function):
    @staticmethod
    def symbolic(g, query, row_stride, kv_cache, name, algorithm, *args):
        from torch.onnx.symbolic_helper import _get_tensor_sizes
        shape = _get_tensor_sizes(query)[:2] + [row_stride]
        out_type = torch._C.TensorType.get().with_dtype(torch.int32).with_sizes(shape)
        attrs = dict(algorithm_s=algorithm, kv_cache_i=int(kv_cache), name_s=name)
        if algorithm == 'SlidingWindow':
            attrs['window_size_i'] = row_stride - 1
        elif algorithm == 'QSA':
            *args, ratio, budget, epsilon = args
            attrs.update(compress_ratio_i=ratio, token_budget_i=budget, epsilon_f=epsilon)
        else:
            raise ValueError(f'Unknown sparse attention algorithm {algorithm}')
        return g.op('LlmExporter::SparseAttentionIndexer', query, *args, **attrs).setType(out_type)

    @staticmethod
    def forward(ctx, query, row_stride, kv_cache, name, algorithm, *args):
        return query.new_zeros((*query.shape[:2], row_stride), dtype=torch.int32)


class FusedQSAIndexer(torch.nn.Module):
    def __init__(self, compress_ratio, token_budget, epsilon, kv_cache, name):
        super().__init__()
        if compress_ratio <= 0 or token_budget < compress_ratio or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError('Invalid QSA compression, budget or RMSNorm epsilon')
        self.kv_cache = kv_cache
        self.name = name
        self.compress_ratio = compress_ratio
        self.token_budget = token_budget
        self.epsilon = epsilon

    def forward(self, index_query, index_key, index_weight, cosine, sine, mask):
        stride = (self.token_budget // self.compress_ratio + 1) * self.compress_ratio
        return FusedSparseAttentionIndexerOp.apply(
            index_query, stride, self.kv_cache, self.name, 'QSA', index_key, index_weight,
            cosine, sine, mask, self.compress_ratio, self.token_budget, self.epsilon)


class FusedRoPEOp(torch.autograd.Function):
    @staticmethod
    def symbolic(g, query, key, cos, sin, q_norm_weight, k_norm_weight, rope_cut_head_dim, num_head,
                 kv_num_head, head_dim, q_norm_eps, k_norm_eps, q_norm, k_norm, name):
        kwargs = {
            "rope_cut_head_dim_i": rope_cut_head_dim,
            "num_head_i": num_head,
            "kv_num_head_i": kv_num_head,
            "head_dim_i": head_dim,
            "q_norm_eps_f": q_norm_eps,
            "k_norm_eps_f": k_norm_eps,
            "q_norm_i": q_norm,
            "k_norm_i": k_norm,
            "name_s": name,
        }
        query_output, key_output = g.op(
            "LlmExporter::FusedRoPE",
            query,
            key,
            cos,
            sin,
            q_norm_weight,
            k_norm_weight,
            **kwargs,
            outputs=2,
        )
        query_output.setType(query.type())
        key_output.setType(key.type())
        return query_output, key_output

    @staticmethod
    def forward(ctx, query, key, cos, sin, q_norm_weight, k_norm_weight, rope_cut_head_dim, num_head,
                kv_num_head, head_dim, q_norm_eps, k_norm_eps, q_norm, k_norm, name):
        return query, key

class FusedRoPE(torch.nn.Module):
    def __init__(self, rope_cut_head_dim, num_head, kv_num_head, head_dim, name):
        super(FusedRoPE, self).__init__()
        self.rope_cut_head_dim = int(rope_cut_head_dim)
        self.num_head = int(num_head)
        self.kv_num_head = int(kv_num_head)
        self.head_dim = int(head_dim)
        self.name = name

    @staticmethod
    def norm_eps(norm):
        if hasattr(norm, 'variance_epsilon'):
            return float(norm.variance_epsilon)
        return float(norm.eps)

    def forward(self, query, key, cos, sin, q_norm=None, k_norm=None):
        q_norm_weight = query.new_empty((0,)) if q_norm is None else q_norm.weight
        k_norm_weight = key.new_empty((0,)) if k_norm is None else k_norm.weight
        q_norm_eps = 0.0 if q_norm is None else self.norm_eps(q_norm)
        k_norm_eps = 0.0 if k_norm is None else self.norm_eps(k_norm)
        return FusedRoPEOp.apply(
            query,
            key,
            cos,
            sin,
            q_norm_weight,
            k_norm_weight,
            self.rope_cut_head_dim,
            self.num_head,
            self.kv_num_head,
            self.head_dim,
            q_norm_eps,
            k_norm_eps,
            int(q_norm is not None),
            int(k_norm is not None),
            self.name,
        )

class IndexedLinearOp(torch.autograd.Function):
    @staticmethod
    def symbolic(g, hidden_states, selected_experts, out_features, input_mode, name, fusedActivation, up_name):
        kwargs = {
            "out_features_i": out_features,
            "input_mode_i": input_mode,
            "name_s": name,
            "fusedActivation_i": int(fusedActivation),
            "up_name_s": up_name,
        }
        from torch.onnx.symbolic_helper import _get_tensor_sizes
        out_sizes = _get_tensor_sizes(selected_experts) + [out_features]
        output_type = hidden_states.type().with_sizes(out_sizes)
        return g.op("LlmExporter::IndexedLinear", hidden_states, selected_experts, **kwargs).setType(output_type)

    @staticmethod
    def forward(ctx, hidden_states, selected_experts, out_features, input_mode, name, fusedActivation, up_name):
        return hidden_states.new_zeros((*selected_experts.shape, out_features))


class IndexedLinear(torch.nn.Module):
    """Weight-free export placeholder; the converter writes the expert bank."""
    SILU = 34  # UnaryOpOperation.SILU in schema/default/TensorflowOp.fbs.

    def __init__(self, in_features, out_features, input_mode, name):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.input_mode = input_mode
        self.name = name
        self.fusedActivation = -1
        self.up_name = ''

    def forward(self, hidden_states, selected_experts):
        return IndexedLinearOp.apply(hidden_states, selected_experts, self.out_features, self.input_mode, self.name,
                                     self.fusedActivation, self.up_name)

class FusedLinearAttentionOp(torch.autograd.Function):
    """
    Unified Custom Op for Linear Attention variants.

    Inputs (Tensors):
      short_conv uses only [qkv, conv_weight]; the following layout is for recurrent variants.
      0: qkv          [B, D, L]   - QKV projection output (before conv)
      1: gate         [B, L, H]   - Pre-computed decay factor
      2: beta         [B, L, H]   - Pre-computed learning rate (optional)
      3: conv_weight  [D, 1, K]   - Causal conv weight (optional)
      4: conv_bias    [D]         - Causal conv bias (optional)

    Attributes:
      type:             "gated_delta_rule" | "mamba" | "rwkv" | "gla" | "retnet"
      key_dim:          K total dim = num_k_heads * head_k_dim
      value_dim:        V total dim = num_v_heads * head_v_dim
      num_k_heads:      number of K/Q heads
      num_v_heads:      number of V heads (may differ from K for GQA)
      head_k_dim:       per-head K dimension
      head_v_dim:       per-head V dimension
      use_qk_l2norm:    whether to L2-normalize Q and K

    Output:
      0: attn_out  [B, L, num_v_heads, head_v_dim]

    Internal State (managed by MNN Execution, not in graph):
      conv_state:  [B, D, kernel_size - 1]
      rnn_state:   [B, num_v_heads, head_k_dim, head_v_dim]
    """
    @staticmethod
    def symbolic(g, qkv, gate, beta, conv_weight, name, attn_type,
                 num_k_heads, num_v_heads, head_k_dim, head_v_dim, use_qk_l2norm,
                 gate_fold=0, gate_coef=None, gate_bias=None):
        kwargs = {
            "name_s": name,
            "attn_type_s": attn_type,
            "num_k_heads_i": num_k_heads,
            "num_v_heads_i": num_v_heads,
            "head_k_dim_i": head_k_dim,
            "head_v_dim_i": head_v_dim,
            "use_qk_l2norm_i": int(use_qk_l2norm),
            "gate_fold_i": int(gate_fold),
        }
        if gate_fold and gate_coef is not None:
            # _f suffix + list value: _add_attribute auto-promotes to a FLOATS
            # attribute named gate_coef (its pattern rejects a literal _fs).
            kwargs["gate_coef_f"] = list(gate_coef)
        if gate_fold and gate_bias is not None:
            kwargs["gate_bias_f"] = list(gate_bias)
        inputs = [qkv, conv_weight] if attn_type == "short_conv" else [qkv, gate, beta, conv_weight]
        from torch.onnx.symbolic_helper import _get_tensor_sizes
        qkv_sizes = _get_tensor_sizes(qkv)
        # qkv shape is [Batch, Dim, SeqLen]
        batch_size = qkv_sizes[0]
        seq_len = qkv_sizes[2]

        out_sizes = [batch_size, seq_len, num_v_heads, head_v_dim]
        output_type = qkv.type().with_sizes(out_sizes)

        return g.op("LlmExporter::FusedLinearAttention", *inputs, **kwargs).setType(output_type)

    @staticmethod
    def forward(ctx, qkv, gate, beta, conv_weight, name, attn_type,
                num_k_heads, num_v_heads, head_k_dim, head_v_dim, use_qk_l2norm,
                gate_fold=0, gate_coef=None, gate_bias=None):
        # Dummy forward: return correct output shape
        # qkv: [B, D, L] -> output: [B, L, num_v_heads, head_v_dim]
        batch_size = qkv.shape[0]
        seq_len = qkv.shape[2]
        return qkv.new_zeros([batch_size, seq_len, num_v_heads, head_v_dim])

class FusedLinearAttention(torch.nn.Module):
    def __init__(self, name, attn_type, num_k_heads, num_v_heads, head_k_dim, head_v_dim, use_qk_l2norm,
                 gate_fold=False, gate_coef=None, gate_bias=None):
        super(FusedLinearAttention, self).__init__()
        self.name = name
        self.attn_type = attn_type
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.use_qk_l2norm = use_qk_l2norm
        self.gate_fold = gate_fold
        self.gate_coef = gate_coef
        self.gate_bias = gate_bias

    def forward(self, qkv, gate=None, beta=None, conv_weight=None):
        return FusedLinearAttentionOp.apply(qkv, gate, beta, conv_weight, self.name,
                                      self.attn_type, self.num_k_heads, self.num_v_heads,
                                      self.head_k_dim, self.head_v_dim, self.use_qk_l2norm,
                                      self.gate_fold, self.gate_coef, self.gate_bias)
