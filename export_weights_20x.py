"""
Export stripped weights, test data and packed weight blob for freestyle20x model.
"""
import torch
import numpy as np
import onnxruntime
import os
from model_20x import (KataGoModel20x, SPATIAL_ACTIVE, GLOBAL_ACTIVE,
                       POLICY_CHANNEL, MISCVALUE_INDEX, MOREMISCVALUE_INDEX)

OUTPUT_DIR = r'.\weights_20x'
TEST_DIR = r'.\test_data_20x'
PACKED_FILE = r'.\weights_20x_packed.bin'


def save_tensor(tensor, filepath):
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().numpy()
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    arr.tofile(filepath)


def to_np(tensor):
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().numpy()
    return np.ascontiguousarray(tensor, dtype=np.float32)


def export_weights(onnx_path):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = KataGoModel20x.from_onnx(onnx_path)
    model.eval()

    # 共享的 RoPE 表（所有 block 相同，只导出一份）
    cos_table = to_np(model.blocks[0].attn.rope.cos_table)
    sin_table = to_np(model.blocks[0].attn.rope.sin_table)
    for i in range(1, model.num_blocks):
        assert np.array_equal(cos_table, to_np(model.blocks[i].attn.rope.cos_table))
        assert np.array_equal(sin_table, to_np(model.blocks[i].attn.rope.sin_table))

    save_tensor(model.conv_spatial.weight, os.path.join(OUTPUT_DIR, 'conv_spatial_weight.bin'))
    save_tensor(model.linear_global.weight, os.path.join(OUTPUT_DIR, 'linear_global_weight.bin'))

    for i in range(model.num_blocks):
        block_dir = os.path.join(OUTPUT_DIR, f'block{i}')
        os.makedirs(block_dir, exist_ok=True)
        block = model.blocks[i]
        save_tensor(block.attn.norm1.weight, os.path.join(block_dir, 'norm1_weight.bin'))
        save_tensor(block.attn.q_proj.weight, os.path.join(block_dir, 'q_weight.bin'))
        save_tensor(block.attn.k_proj.weight, os.path.join(block_dir, 'k_weight.bin'))
        save_tensor(block.attn.v_proj.weight, os.path.join(block_dir, 'v_weight.bin'))
        save_tensor(block.attn.out_proj.weight, os.path.join(block_dir, 'out_weight.bin'))
        save_tensor(block.ffn.norm2.weight, os.path.join(block_dir, 'norm2_weight.bin'))
        save_tensor(block.ffn.ffn_linear1.weight, os.path.join(block_dir, 'ffn1_weight.bin'))
        save_tensor(block.ffn.ffn_gate.weight, os.path.join(block_dir, 'gate_weight.bin'))
        save_tensor(block.ffn.ffn_linear2.weight, os.path.join(block_dir, 'ffn2_weight.bin'))

    save_tensor(cos_table, os.path.join(OUTPUT_DIR, 'rope_cos.bin'))
    save_tensor(sin_table, os.path.join(OUTPUT_DIR, 'rope_sin.bin'))

    save_tensor(model.norm_trunkfinal.sub.flatten(), os.path.join(OUTPUT_DIR, 'trunk_sub.bin'))
    save_tensor(model.norm_trunkfinal.div.flatten(), os.path.join(OUTPUT_DIR, 'trunk_div.bin'))
    save_tensor(model.norm_trunkfinal.mul.flatten(), os.path.join(OUTPUT_DIR, 'trunk_mul.bin'))
    save_tensor(model.norm_trunkfinal.beta.flatten(), os.path.join(OUTPUT_DIR, 'trunk_beta.bin'))

    save_tensor(model.policy_conv1p.weight, os.path.join(OUTPUT_DIR, 'policy_conv1p_weight.bin'))
    save_tensor(model.policy_conv1g.weight, os.path.join(OUTPUT_DIR, 'policy_conv1g_weight.bin'))
    save_tensor(model.policy_biasg, os.path.join(OUTPUT_DIR, 'policy_biasg.bin'))
    save_tensor(model.policy_linear_pass.weight, os.path.join(OUTPUT_DIR, 'policy_linear_pass_weight.bin'))
    save_tensor(model.policy_linear_g.weight, os.path.join(OUTPUT_DIR, 'policy_linear_g_weight.bin'))
    save_tensor(model.policy_bias2, os.path.join(OUTPUT_DIR, 'policy_bias2.bin'))
    save_tensor(model.policy_conv2p.weight, os.path.join(OUTPUT_DIR, 'policy_conv2p_weight.bin'))

    save_tensor(model.value_conv1.weight, os.path.join(OUTPUT_DIR, 'value_conv1_weight.bin'))
    save_tensor(model.value_bias1, os.path.join(OUTPUT_DIR, 'value_bias1.bin'))
    save_tensor(model.value_linear2.weight, os.path.join(OUTPUT_DIR, 'value_linear2_weight.bin'))
    save_tensor(model.value_linear2.bias, os.path.join(OUTPUT_DIR, 'value_linear2_bias.bin'))
    save_tensor(model.value_linear_valuehead.weight, os.path.join(OUTPUT_DIR, 'value_linear_valuehead_weight.bin'))
    save_tensor(model.value_linear_valuehead.bias, os.path.join(OUTPUT_DIR, 'value_linear_valuehead_bias.bin'))
    save_tensor(model.value_linear_miscvaluehead.weight, os.path.join(OUTPUT_DIR, 'value_linear_miscvaluehead_weight.bin'))
    save_tensor(model.value_linear_miscvaluehead.bias, os.path.join(OUTPUT_DIR, 'value_linear_miscvaluehead_bias.bin'))
    save_tensor(model.value_linear_moremiscvaluehead.weight, os.path.join(OUTPUT_DIR, 'value_linear_moremiscvaluehead_weight.bin'))
    save_tensor(model.value_linear_moremiscvaluehead.bias, os.path.join(OUTPUT_DIR, 'value_linear_moremiscvaluehead_bias.bin'))

    print(f"All weights exported to {OUTPUT_DIR}")
    return model


def export_packed_weights(model):
    """按 C 端 load_weights_from_mem 的顺序打包所有浮点权重为一个二进制文件。"""
    parts = []

    def add(t):
        parts.append(to_np(t).reshape(-1))

    add(model.conv_spatial.weight)
    add(model.linear_global.weight)
    for i in range(model.num_blocks):
        block = model.blocks[i]
        add(block.attn.norm1.weight)
        add(block.attn.q_proj.weight)
        add(block.attn.k_proj.weight)
        add(block.attn.v_proj.weight)
        add(block.attn.out_proj.weight)
        add(block.ffn.norm2.weight)
        add(block.ffn.ffn_linear1.weight)
        add(block.ffn.ffn_gate.weight)
        add(block.ffn.ffn_linear2.weight)
    add(model.blocks[0].attn.rope.cos_table)
    add(model.blocks[0].attn.rope.sin_table)
    add(model.norm_trunkfinal.sub)
    add(model.norm_trunkfinal.div)
    add(model.norm_trunkfinal.mul)
    add(model.norm_trunkfinal.beta)
    add(model.policy_conv1p.weight)
    add(model.policy_conv1g.weight)
    add(model.policy_biasg)
    add(model.policy_linear_pass.weight)
    add(model.policy_linear_g.weight)
    add(model.policy_bias2)
    add(model.policy_conv2p.weight)
    add(model.value_conv1.weight)
    add(model.value_bias1)
    add(model.value_linear2.weight)
    add(model.value_linear2.bias)
    add(model.value_linear_valuehead.weight)
    add(model.value_linear_valuehead.bias)
    add(model.value_linear_miscvaluehead.weight)
    add(model.value_linear_miscvaluehead.bias)
    add(model.value_linear_moremiscvaluehead.weight)
    add(model.value_linear_moremiscvaluehead.bias)

    blob = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
    blob.tofile(PACKED_FILE)
    print(f"Packed weights: {PACKED_FILE} ({blob.size} floats, {blob.nbytes} bytes)")
    return blob


def export_test_data(onnx_path, model):
    os.makedirs(TEST_DIR, exist_ok=True)
    np.random.seed(42)
    batch_size = 1
    input_spatial = np.random.randn(batch_size, 22, 20, 20).astype(np.float32)
    input_global = np.random.randn(batch_size, 39).astype(np.float32)

    # 被精简掉的输入按真实情况置 0
    sp_mask = np.zeros(22, dtype=np.float32)
    sp_mask[SPATIAL_ACTIVE] = 1.0
    input_spatial *= sp_mask[None, :, None, None]
    gl_mask = np.zeros(39, dtype=np.float32)
    gl_mask[GLOBAL_ACTIVE] = 1.0
    input_global *= gl_mask[None, :]

    save_tensor(input_spatial, os.path.join(TEST_DIR, 'input_spatial.bin'))
    save_tensor(input_global, os.path.join(TEST_DIR, 'input_global.bin'))

    ort_session = onnxruntime.InferenceSession(onnx_path)
    ort_inputs = {'input_spatial': input_spatial, 'input_global': input_global}
    ort_outputs = ort_session.run(None, ort_inputs)

    # 参考输出同样只保留精简后实际使用的部分
    refs = {
        'policy': ort_outputs[0][:, POLICY_CHANNEL:POLICY_CHANNEL + 1, :],
        'value': ort_outputs[1],
        'miscvalue': ort_outputs[2][:, MISCVALUE_INDEX:MISCVALUE_INDEX + 1],
        'moremiscvalue': ort_outputs[3][:, MOREMISCVALUE_INDEX:MOREMISCVALUE_INDEX + 1],
    }
    for name, arr in refs.items():
        save_tensor(arr, os.path.join(TEST_DIR, f'output_{name}.bin'))
        print(f"  {name}: shape={arr.shape}, first3={arr.flatten()[:3]}")

    print(f"Test data exported to {TEST_DIR}")


if __name__ == '__main__':
    onnx_path = r'.\freestyle20x.onnx'
    model = export_weights(onnx_path)
    export_packed_weights(model)
    export_test_data(onnx_path, model)
