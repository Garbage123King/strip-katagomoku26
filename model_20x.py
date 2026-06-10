"""
Pure PyTorch implementation of KataGo freestyle20x model extracted from ONNX.

Model: b6c96 (6 blocks, 96 channels, 3 heads)
Board: 20x20 freestyle (no edge constraints)
Architecture: Transformer with Rotary Position Encoding (RoPE)

Inputs:
  - input_spatial: [B, 22, 20, 20]
  - input_global:  [B, 39]

Outputs:
  - out_policy:        [B, 4, 401]
  - out_value:         [B, 3]
  - out_miscvalue:     [B, 10]
  - out_moremiscvalue: [B, 8]
  - out_ownership:     [B, 1, 20, 20]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import onnx
import onnx.numpy_helper
import onnxruntime
import math


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x * x
        mean = norm.mean(dim=-1, keepdim=True)
        rms = torch.sqrt(mean + self.eps)
        x_normed = x / rms
        return self.weight * x_normed


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class BatchNormBias(nn.Module):
    def __init__(self, num_features, eps=1e-6):
        super().__init__()
        self.sub = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        self.div = nn.Parameter(torch.ones(1, num_features, 1, 1))
        self.mul = nn.Parameter(torch.ones(1, num_features, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        self.eps = eps

    def forward(self, x):
        x = (x - self.sub) / self.div
        x = x * self.mul + self.beta
        return x


class RotaryPositionEncoding(nn.Module):
    def __init__(self, num_heads, head_dim):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.cos_table = nn.Parameter(torch.zeros(0, 0), requires_grad=False)
        self.sin_table = nn.Parameter(torch.zeros(0, 0), requires_grad=False)

    def set_tables(self, cos_t, sin_t):
        self.cos_table = nn.Parameter(torch.from_numpy(cos_t.copy()), requires_grad=False)
        self.sin_table = nn.Parameter(torch.from_numpy(sin_t.copy()), requires_grad=False)

    def forward(self, x):
        cos = self.cos_table.unsqueeze(0).unsqueeze(2)
        sin = self.sin_table.unsqueeze(0).unsqueeze(2)
        B, N, H, D = x.shape
        x_pairs = x.reshape(B, N, H, D // 2, 2)
        x_even = x_pairs[..., 0]
        x_odd = x_pairs[..., 1]
        neg_x_odd = -x_odd
        x_rot_pairs = torch.stack([neg_x_odd, x_even], dim=-1)
        x_rotated = x_rot_pairs.reshape(B, N, H, D)
        output = x * cos + x_rotated * sin
        return output


class AttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, q_weight, k_weight, v_weight, out_weight,
                 norm1_weight, cos_table, sin_table):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dim = dim
        self.norm1 = RMSNorm(dim)
        self.norm1.weight = nn.Parameter(torch.from_numpy(norm1_weight))
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.q_proj.weight = nn.Parameter(torch.from_numpy(q_weight.T))
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj.weight = nn.Parameter(torch.from_numpy(k_weight.T))
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj.weight = nn.Parameter(torch.from_numpy(v_weight.T))
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj.weight = nn.Parameter(torch.from_numpy(out_weight.T))
        self.rope = RotaryPositionEncoding(num_heads, self.head_dim)
        self.rope.set_tables(cos_table, sin_table)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        x_flat = x.reshape(B, C, N).transpose(1, 2)
        residual = x_flat.float()
        x_normed = self.norm1(x_flat.float())
        q = self.q_proj(x_normed)
        k = self.k_proj(x_normed)
        v = self.v_proj(x_normed)
        q = q.reshape(B, N, self.num_heads, self.head_dim)
        k = k.reshape(B, N, self.num_heads, self.head_dim)
        v = v.reshape(B, N, self.num_heads, self.head_dim)
        q = self.rope(q)
        k = self.rope(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, N, self.dim)
        out = self.out_proj(out)
        x_flat = (residual + out).to(x.dtype)
        return x_flat


class FFNBlock(nn.Module):
    def __init__(self, dim, ffn_dim, linear1_weight, gate_weight, linear2_weight, norm2_weight):
        super().__init__()
        self.norm2 = RMSNorm(dim)
        self.norm2.weight = nn.Parameter(torch.from_numpy(norm2_weight))
        self.ffn_linear1 = nn.Linear(dim, ffn_dim, bias=False)
        self.ffn_linear1.weight = nn.Parameter(torch.from_numpy(linear1_weight.T))
        self.ffn_gate = nn.Linear(dim, ffn_dim, bias=False)
        self.ffn_gate.weight = nn.Parameter(torch.from_numpy(gate_weight.T))
        self.ffn_linear2 = nn.Linear(ffn_dim, dim, bias=False)
        self.ffn_linear2.weight = nn.Parameter(torch.from_numpy(linear2_weight.T))

    def forward(self, x_flat):
        residual = x_flat.float()
        x_normed = self.norm2(x_flat.float())
        x1 = self.ffn_linear1(x_normed)
        x_gate = self.ffn_gate(x_normed)
        x_ffn = F.silu(x1) * x_gate
        x_ffn = self.ffn_linear2(x_ffn)
        x_flat = (residual + x_ffn).to(x_flat.dtype)
        return x_flat


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_dim, q_weight, k_weight, v_weight, out_weight,
                 norm1_weight, norm2_weight, ffn1_weight, gate_weight, ffn2_weight,
                 cos_table, sin_table):
        super().__init__()
        self.attn = AttentionBlock(dim, num_heads, q_weight, k_weight, v_weight, out_weight,
                                    norm1_weight, cos_table, sin_table)
        self.ffn = FFNBlock(dim, ffn_dim, ffn1_weight, gate_weight, ffn2_weight, norm2_weight)

    def forward(self, x):
        x_flat = self.attn(x)
        x_flat = self.ffn(x_flat)
        B, C, H, W = x.shape
        x = x_flat.transpose(1, 2).reshape(B, C, H, W)
        return x


class KataGoModel20x(nn.Module):
    def __init__(self):
        super().__init__()
        self.dim = 96
        self.num_heads = 3
        self.head_dim = 32
        self.ffn_dim = 256
        self.num_blocks = 11
        self.board_size = 20

    @classmethod
    def from_onnx(cls, onnx_path):
        model = cls()
        onnx_model = onnx.load(onnx_path)

        weights = {}
        for init in onnx_model.graph.initializer:
            weights[init.name] = onnx.numpy_helper.to_array(init).copy()

        for node in onnx_model.graph.node:
            if node.op_type == 'Constant':
                for a in node.attribute:
                    if a.name == 'value':
                        try:
                            arr = onnx.numpy_helper.to_array(a.t)
                            if arr.shape == (400, 32):
                                weights[node.name] = arr.copy()
                        except:
                            pass

        # Conv spatial
        model.conv_spatial = nn.Conv2d(22, 96, kernel_size=3, stride=1, padding=1, bias=False)
        model.conv_spatial.weight = nn.Parameter(torch.from_numpy(weights['model.conv_spatial.weight']))

        # Global linear
        model.linear_global = nn.Linear(39, 96, bias=False)
        model.linear_global.weight = nn.Parameter(torch.from_numpy(weights['onnx::MatMul_2983'].T))

        # Transformer blocks
        model.blocks = nn.ModuleList()
        for i in range(model.num_blocks):
            block_weights = cls._extract_block_weights(onnx_model, weights, i)
            cos_table = cls._get_table(onnx_model, i, is_cos=True)
            sin_table = cls._get_table(onnx_model, i, is_cos=False)

            block = TransformerBlock(
                dim=model.dim, num_heads=model.num_heads, ffn_dim=model.ffn_dim,
                q_weight=block_weights['q'], k_weight=block_weights['k'],
                v_weight=block_weights['v'], out_weight=block_weights['out'],
                norm1_weight=block_weights['norm1'], norm2_weight=block_weights['norm2'],
                ffn1_weight=block_weights['ffn1'], gate_weight=block_weights['gate'],
                ffn2_weight=block_weights['ffn2'],
                cos_table=cos_table, sin_table=sin_table,
            )
            model.blocks.append(block)

        # Trunk final norm
        model.norm_trunkfinal = BatchNormBias(96)
        model.norm_trunkfinal.sub = nn.Parameter(torch.from_numpy(weights['onnx::Sub_3226']))
        model.norm_trunkfinal.div = nn.Parameter(torch.from_numpy(weights['onnx::Div_3227']))
        model.norm_trunkfinal.mul = nn.Parameter(torch.from_numpy(weights['onnx::Mul_3228']))
        model.norm_trunkfinal.beta = nn.Parameter(torch.from_numpy(weights['model.norm_trunkfinal.beta']))
        model.act_trunkfinal = Swish()

        # Policy head
        model.policy_conv1p = nn.Conv2d(96, 32, kernel_size=1, bias=False)
        model.policy_conv1p.weight = nn.Parameter(torch.from_numpy(weights['model.policy_head.conv1p.weight']))
        model.policy_conv1g = nn.Conv2d(96, 32, kernel_size=1, bias=False)
        model.policy_conv1g.weight = nn.Parameter(torch.from_numpy(weights['model.policy_head.conv1g.weight']))
        model.policy_biasg = nn.Parameter(torch.from_numpy(weights['model.policy_head.biasg.beta']))
        model.policy_actg = Swish()
        model.policy_linear_pass = nn.Linear(96, 4, bias=False)
        model.policy_linear_pass.weight = nn.Parameter(torch.from_numpy(weights['onnx::MatMul_3232'].T))
        model.policy_linear_g = nn.Linear(96, 32, bias=False)
        model.policy_linear_g.weight = nn.Parameter(torch.from_numpy(weights['onnx::MatMul_3233'].T))
        model.policy_bias2 = nn.Parameter(torch.from_numpy(weights['model.policy_head.bias2.beta']))
        model.policy_act2 = Swish()
        model.policy_conv2p = nn.Conv2d(32, 4, kernel_size=1, bias=False)
        model.policy_conv2p.weight = nn.Parameter(torch.from_numpy(weights['model.policy_head.conv2p.weight']))

        # Value head
        model.value_conv1 = nn.Conv2d(96, 32, kernel_size=1, bias=False)
        model.value_conv1.weight = nn.Parameter(torch.from_numpy(weights['model.value_head.conv1.weight']))
        model.value_bias1 = nn.Parameter(torch.from_numpy(weights['model.value_head.bias1.beta']))
        model.value_act1 = Swish()
        model.value_linear2 = nn.Linear(96, 64)
        model.value_linear2.weight = nn.Parameter(torch.from_numpy(weights['model.value_head.linear2.weight']))
        model.value_linear2.bias = nn.Parameter(torch.from_numpy(weights['model.value_head.linear2.bias']))
        model.value_act2 = Swish()
        model.value_linear_valuehead = nn.Linear(64, 3)
        model.value_linear_valuehead.weight = nn.Parameter(torch.from_numpy(weights['model.value_head.linear_valuehead.weight']))
        model.value_linear_valuehead.bias = nn.Parameter(torch.from_numpy(weights['model.value_head.linear_valuehead.bias']))
        model.value_linear_miscvaluehead = nn.Linear(64, 10)
        model.value_linear_miscvaluehead.weight = nn.Parameter(torch.from_numpy(weights['model.value_head.linear_miscvaluehead.weight']))
        model.value_linear_miscvaluehead.bias = nn.Parameter(torch.from_numpy(weights['model.value_head.linear_miscvaluehead.bias']))
        model.value_linear_moremiscvaluehead = nn.Linear(64, 8)
        model.value_linear_moremiscvaluehead.weight = nn.Parameter(torch.from_numpy(weights['model.value_head.linear_moremiscvaluehead.weight']))
        model.value_linear_moremiscvaluehead.bias = nn.Parameter(torch.from_numpy(weights['model.value_head.linear_moremiscvaluehead.bias']))
        model.value_conv_ownership = nn.Conv2d(32, 1, kernel_size=1, bias=False)
        model.value_conv_ownership.weight = nn.Parameter(torch.from_numpy(weights['model.value_head.conv_ownership.weight']))

        return model

    @staticmethod
    def _extract_block_weights(onnx_model, weights, block_idx):
        prefix = f'/model/blocks.{block_idx}/'
        init_names = set()
        for init in onnx_model.graph.initializer:
            init_names.add(init.name)

        result = {}
        result['norm1'] = weights[f'model.blocks.{block_idx}.norm1.weight'].copy()
        result['norm2'] = weights[f'model.blocks.{block_idx}.norm2.weight'].copy()

        for node in onnx_model.graph.node:
            if node.op_type == 'MatMul' and node.name.startswith(prefix):
                weight_name = node.input[1]
                if weight_name in init_names:
                    node_path = node.name
                    layer_name = node_path[len(prefix):]
                    layer_name = layer_name.rsplit('/MatMul', 1)[0]

                    if layer_name == 'q_proj':
                        result['q'] = weights[weight_name]
                    elif layer_name == 'k_proj':
                        result['k'] = weights[weight_name]
                    elif layer_name == 'v_proj':
                        result['v'] = weights[weight_name]
                    elif layer_name == 'out_proj':
                        result['out'] = weights[weight_name]
                    elif layer_name == 'ffn_linear1':
                        result['ffn1'] = weights[weight_name]
                    elif layer_name == 'ffn_linear_gate':
                        result['gate'] = weights[weight_name]
                    elif layer_name == 'ffn_linear2':
                        result['ffn2'] = weights[weight_name]
        return result

    @staticmethod
    def _get_table(onnx_model, block_idx, is_cos=True):
        for node in onnx_model.graph.node:
            if node.op_type == 'Constant' and f'blocks.{block_idx}' in node.name:
                for a in node.attribute:
                    if a.name == 'value':
                        try:
                            arr = onnx.numpy_helper.to_array(a.t)
                            if arr.shape == (400, 32):
                                if is_cos and arr[0, 0] > 0.9:
                                    return arr
                                if not is_cos and abs(arr[0, 0]) < 0.1:
                                    return arr
                        except:
                            pass
        # Fallback to block 0
        for node in onnx_model.graph.node:
            if node.op_type == 'Constant' and 'blocks.0' in node.name:
                for a in node.attribute:
                    if a.name == 'value':
                        try:
                            arr = onnx.numpy_helper.to_array(a.t)
                            if arr.shape == (400, 32):
                                if is_cos and arr[0, 0] > 0.9:
                                    return arr
                                if not is_cos and abs(arr[0, 0]) < 0.1:
                                    return arr
                        except:
                            pass
        raise ValueError(f"Could not find {'cos' if is_cos else 'sin'} table for block {block_idx}")

    def forward(self, input_spatial, input_global):
        B = input_spatial.shape[0]
        BS = self.board_size  # 20

        # Initial embedding
        x = self.conv_spatial(input_spatial)
        g_emb = self.linear_global(input_global)
        g_emb = g_emb.unsqueeze(-1).unsqueeze(-1)
        x = x + g_emb

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Trunk final norm + activation
        x = self.norm_trunkfinal(x)
        x = self.act_trunkfinal(x)

        # Policy head
        policy_p = self.policy_conv1p(x)
        policy_g = self.policy_conv1g(x)
        policy_g = policy_g + self.policy_biasg
        policy_g = self.policy_actg(policy_g)
        policy_gpool_feat = self._policy_gpool(policy_g)
        policy_pass_logits = self.policy_linear_pass(policy_gpool_feat)
        policy_g_bias = self.policy_linear_g(policy_gpool_feat)
        policy_g_bias = policy_g_bias.unsqueeze(-1).unsqueeze(-1)
        policy_combined = policy_p + policy_g_bias
        policy_combined = policy_combined + self.policy_bias2
        policy_combined = self.policy_act2(policy_combined)
        policy_spatial = self.policy_conv2p(policy_combined)
        policy_spatial = policy_spatial.reshape(B, 4, BS * BS)
        policy_pass_logits = policy_pass_logits.unsqueeze(-1)
        out_policy = torch.cat([policy_spatial, policy_pass_logits], dim=2)

        # Value head
        value_x = self.value_conv1(x)
        value_x = value_x + self.value_bias1
        value_act = self.value_act1(value_x)
        out_ownership = self.value_conv_ownership(value_act)
        value_gpool_feat = self._value_gpool(value_act)
        value_h = self.value_linear2(value_gpool_feat)
        value_h = self.value_act2(value_h)
        out_value = self.value_linear_valuehead(value_h)
        out_miscvalue = self.value_linear_miscvaluehead(value_h)
        out_moremiscvalue = self.value_linear_moremiscvaluehead(value_h)

        return out_policy, out_value, out_miscvalue, out_moremiscvalue, out_ownership

    def _policy_gpool(self, x):
        B, C, H, W = x.shape
        x_float = x.float()
        scale_val = math.sqrt(H * W) - 14  # sqrt(400) - 14 = 6
        mean_pool = x_float.mean(dim=[2, 3], keepdim=True)
        scaled_mean = mean_pool * (scale_val / 10.0)
        max_pool = x_float.reshape(B, C, -1).max(dim=-1, keepdim=True)[0].unsqueeze(-1)
        pooled = torch.cat([mean_pool, scaled_mean, max_pool], dim=1)
        pooled = pooled.squeeze(-1).squeeze(-1)
        return pooled

    def _value_gpool(self, x):
        B, C, H, W = x.shape
        x_float = x.float()
        scale_val = math.sqrt(H * W) - 14
        mean_pool = x_float.mean(dim=[2, 3], keepdim=True)
        scaled_mean = mean_pool * (scale_val / 10.0)
        quad_feat = mean_pool * (scale_val * scale_val / 100.0 - 0.1)
        pooled = torch.cat([mean_pool, scaled_mean, quad_feat], dim=1)
        pooled = pooled.squeeze(-1).squeeze(-1)
        return pooled


def verify_model(onnx_path, pytorch_model, atol=1e-4, rtol=1e-3):
    print("=" * 60)
    print("Verifying PyTorch model against ONNX model")
    print("=" * 60)

    ort_session = onnxruntime.InferenceSession(onnx_path)
    np.random.seed(42)
    batch_size = 1
    input_spatial = np.random.randn(batch_size, 22, 20, 20).astype(np.float32)
    input_global = np.random.randn(batch_size, 39).astype(np.float32)

    ort_inputs = {'input_spatial': input_spatial, 'input_global': input_global}
    ort_outputs = ort_session.run(None, ort_inputs)

    output_names = ['out_policy', 'out_value', 'out_miscvalue', 'out_moremiscvalue', 'out_ownership']

    pytorch_model.eval()
    with torch.no_grad():
        pt_outputs = pytorch_model(torch.from_numpy(input_spatial), torch.from_numpy(input_global))

    all_pass = True
    for i, (name, ort_out) in enumerate(zip(output_names, ort_outputs)):
        pt_out = pt_outputs[i].numpy()
        max_diff = np.max(np.abs(ort_out - pt_out))
        mean_diff = np.mean(np.abs(ort_out - pt_out))
        match = np.allclose(ort_out, pt_out, atol=atol, rtol=rtol)
        status = "PASS" if match else "FAIL"
        if not match:
            all_pass = False
        print(f"\n{name}: max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e} [{status}]")
        if not match:
            print(f"  ONNX first5: {ort_out.flatten()[:5]}")
            print(f"  PT   first5: {pt_out.flatten()[:5]}")

    print("\n" + "=" * 60)
    print("ALL PASS" if all_pass else "SOME FAIL")
    print("=" * 60)
    return all_pass


if __name__ == '__main__':
    onnx_path = r'c:\hack_ta\freestyle20x.onnx'
    print("Loading ONNX model and building PyTorch model...")
    model = KataGoModel20x.from_onnx(onnx_path)
    model.eval()
    print(f"Model loaded: {sum(p.numel() for p in model.parameters())} parameters")
    verify_model(onnx_path, model)
