"""
Export weights and test data for freestyle20x model to binary files.
"""
import torch
import numpy as np
import onnxruntime
import os
from model_20x import KataGoModel20x

OUTPUT_DIR = r'c:\hack_ta\weights_20x'
TEST_DIR = r'c:\hack_ta\test_data_20x'


def save_tensor(tensor, filepath):
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().numpy()
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    arr.tofile(filepath)


def export_weights(onnx_path):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = KataGoModel20x.from_onnx(onnx_path)
    model.eval()

    save_tensor(model.conv_spatial.weight, os.path.join(OUTPUT_DIR, 'conv_spatial_weight.bin'))
    save_tensor(model.linear_global.weight, os.path.join(OUTPUT_DIR, 'linear_global_weight.bin'))

    for i in range(11):
        block_dir = os.path.join(OUTPUT_DIR, f'block{i}')
        os.makedirs(block_dir, exist_ok=True)
        block = model.blocks[i]
        save_tensor(block.attn.norm1.weight, os.path.join(block_dir, 'norm1_weight.bin'))
        save_tensor(block.attn.q_proj.weight, os.path.join(block_dir, 'q_weight.bin'))
        save_tensor(block.attn.k_proj.weight, os.path.join(block_dir, 'k_weight.bin'))
        save_tensor(block.attn.v_proj.weight, os.path.join(block_dir, 'v_weight.bin'))
        save_tensor(block.attn.out_proj.weight, os.path.join(block_dir, 'out_weight.bin'))
        save_tensor(block.attn.rope.cos_table, os.path.join(block_dir, 'cos_table.bin'))
        save_tensor(block.attn.rope.sin_table, os.path.join(block_dir, 'sin_table.bin'))
        save_tensor(block.ffn.norm2.weight, os.path.join(block_dir, 'norm2_weight.bin'))
        save_tensor(block.ffn.ffn_linear1.weight, os.path.join(block_dir, 'ffn1_weight.bin'))
        save_tensor(block.ffn.ffn_gate.weight, os.path.join(block_dir, 'gate_weight.bin'))
        save_tensor(block.ffn.ffn_linear2.weight, os.path.join(block_dir, 'ffn2_weight.bin'))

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
    save_tensor(model.value_conv_ownership.weight, os.path.join(OUTPUT_DIR, 'value_conv_ownership_weight.bin'))

    print(f"All weights exported to {OUTPUT_DIR}")
    return model


def export_test_data(onnx_path, model):
    os.makedirs(TEST_DIR, exist_ok=True)
    np.random.seed(42)
    batch_size = 1
    input_spatial = np.random.randn(batch_size, 22, 20, 20).astype(np.float32)
    input_global = np.random.randn(batch_size, 39).astype(np.float32)

    save_tensor(input_spatial, os.path.join(TEST_DIR, 'input_spatial.bin'))
    save_tensor(input_global, os.path.join(TEST_DIR, 'input_global.bin'))

    ort_session = onnxruntime.InferenceSession(onnx_path)
    ort_inputs = {'input_spatial': input_spatial, 'input_global': input_global}
    ort_outputs = ort_session.run(None, ort_inputs)

    output_names = ['policy', 'value', 'miscvalue', 'moremiscvalue', 'ownership']
    for name, arr in zip(output_names, ort_outputs):
        save_tensor(arr, os.path.join(TEST_DIR, f'output_{name}.bin'))
        print(f"  {name}: shape={arr.shape}, first3={arr.flatten()[:3]}")

    print(f"Test data exported to {TEST_DIR}")


if __name__ == '__main__':
    onnx_path = r'c:\hack_ta\freestyle20x.onnx'
    model = export_weights(onnx_path)
    export_test_data(onnx_path, model)
